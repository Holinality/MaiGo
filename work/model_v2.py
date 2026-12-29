# -*- coding: utf-8 -*-
"""Audio/metadata-conditioned compound-event Transformer for maimai charts."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from chart_schema_v2 import FIELD_SIZES, KINDS, MAX_SLOTS


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 8192):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                          * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * scale)
        table[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("table", table.unsqueeze(0), persistent=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.table[:, :value.size(1)]


@dataclass
class ModelConfig:
    audio_features: int = 80
    metadata_features: int = 5
    d_model: int = 384
    nhead: int = 8
    encoder_layers: int = 3
    decoder_layers: int = 8
    dim_ff: int = 1536
    dropout: float = 0.1


class CompoundEmbedding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.embeddings = nn.ModuleDict({name: nn.Embedding(size, d_model)
                                         for name, size in FIELD_SIZES.items()})
        self.norm = nn.LayerNorm(d_model)

    def forward(self, fields: dict[str, torch.Tensor]) -> torch.Tensor:
        value = None
        for name, embedding in self.embeddings.items():
            part = embedding(fields[name])
            value = part if value is None else value + part
        return self.norm(value / math.sqrt(len(self.embeddings)))


class ChartTransformerV2(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.audio_frontend = nn.Sequential(
            nn.Conv1d(config.audio_features, d // 2, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(d // 2, d, 5, stride=2, padding=2), nn.GELU(), nn.GroupNorm(8, d),
        )
        enc_layer = nn.TransformerEncoderLayer(d, config.nhead, config.dim_ff,
                                               config.dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
        self.audio_encoder = nn.TransformerEncoder(enc_layer, config.encoder_layers,
                                                   norm=nn.LayerNorm(d))
        self.global_proj = nn.Linear(config.audio_features, d)
        global_layer = nn.TransformerEncoderLayer(d, config.nhead, config.dim_ff,
                                                  config.dropout, batch_first=True,
                                                  norm_first=True, activation="gelu")
        self.global_encoder = nn.TransformerEncoder(global_layer, 2, norm=nn.LayerNorm(d))
        self.metadata = nn.Sequential(nn.Linear(config.metadata_features, d), nn.GELU(),
                                      nn.Linear(d, d), nn.LayerNorm(d))
        self.compound_embedding = CompoundEmbedding(d)
        self.audio_pos, self.event_pos = PositionalEncoding(d), PositionalEncoding(d)
        dec_layer = nn.TransformerDecoderLayer(d, config.nhead, config.dim_ff,
                                               config.dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec_layer, config.decoder_layers,
                                             norm=nn.LayerNorm(d))
        self.heads = nn.ModuleDict({name: nn.Linear(d, size) for name, size in FIELD_SIZES.items()})
        self.register_buffer("_causal_mask", None, persistent=False)
        self._training_causal_hint = False

    def training_causal_padding(self, previous, previous_padding, target):
        """Check a token minibatch on the host before its nonblocking transfer.

        A real query cannot attend to a suffix of PAD keys under a causal
        mask. Dropping that redundant mask may change ignored PAD outputs.
        The labels alone cannot certify this: a supervised suffix may follow
        a real teacher-forced prefix whose labels were deliberately zeroed.
        """
        tokens = previous.get("token")
        if (not self.training or tokens is None or previous_padding is None
                or any(t.device.type != "cpu" for t in (tokens, target, previous_padding))
                or previous_padding.dtype != torch.bool or tokens.ndim != 2
                or tokens.size(1) == 0 or tokens.shape != target.shape
                or tokens.shape != previous_padding.shape):
            return previous_padding
        pad = previous_padding
        if (not torch.equal(pad, tokens.eq(0)) or pad[:, 0].any()
                or (pad[:, :-1] & ~pad[:, 1:]).any() or (pad & target.ne(0)).any()):
            return previous_padding
        self._training_causal_hint = True
        return None

    def encode_audio(self, audio: torch.Tensor, audio_lengths: torch.Tensor,
                     global_audio: torch.Tensor, metadata: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memory = self.audio_frontend(audio.transpose(1, 2)).transpose(1, 2)
        lengths = torch.div(audio_lengths + 3, 4, rounding_mode="floor").clamp(max=memory.size(1))
        positions = torch.arange(memory.size(1), device=memory.device).unsqueeze(0)
        padding = positions >= lengths.unsqueeze(1)
        memory = self.audio_encoder(self.audio_pos(memory), src_key_padding_mask=padding)
        meta_token = self.metadata(metadata).unsqueeze(1)
        global_memory = self.global_encoder(self.audio_pos(self.global_proj(global_audio)))
        memory = torch.cat((meta_token, global_memory, memory), dim=1)
        prefix_padding = torch.zeros(padding.size(0), 1 + global_memory.size(1),
                                     dtype=torch.bool, device=padding.device)
        padding = torch.cat((prefix_padding, padding), dim=1)
        return memory, padding

    def forward(self, audio: torch.Tensor, audio_lengths: torch.Tensor, global_audio: torch.Tensor,
                metadata: torch.Tensor,
                previous: dict[str, torch.Tensor], previous_padding: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        memory, memory_padding = self.encode_audio(audio, audio_lengths, global_audio, metadata)
        return self.decode_events(memory, memory_padding, previous, previous_padding)

    def decode_events(self, memory: torch.Tensor, memory_padding: torch.Tensor,
                      previous: dict[str, torch.Tensor],
                      previous_padding: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Decode events from cached audio memory (important for autoregressive inference)."""
        target = self.event_pos(self.compound_embedding(previous))
        # The additive mask is faster than fused SDPA for this model's small,
        # heavily padded variable-length batches on the RTX 5070 Laptop.
        length = target.size(1)
        mask = self._causal_mask
        if mask is None or mask.device != target.device or mask.size(0) < length:
            # Grow geometrically. Keep one reusable square, including after evaluation.
            capacity = 1 << max(0, (length - 1).bit_length())
            with torch.inference_mode(False):
                mask = nn.Transformer.generate_square_subsequent_mask(capacity, device=target.device)
            self._causal_mask = mask
        causal = mask[:length, :length]
        if self.training and self._training_causal_hint and previous_padding is None:
            # Keep the real triangular mask for MHA versions that require
            # one. The explicit hint bypasses the decoder's device-side
            # mask comparison. The memory is never assumed causal or dense.
            decoded = self.decoder(target, memory, tgt_mask=causal, tgt_is_causal=True,
                                   memory_key_padding_mask=memory_padding)
        else:
            decoded = self.decoder(target, memory, tgt_mask=causal,
                                   tgt_key_padding_mask=previous_padding,
                                   memory_key_padding_mask=memory_padding)
        return {name: head(decoded) for name, head in self.heads.items()}


KIND_IDS = {name: KINDS.index(name) for name in KINDS}


def masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
              label_smoothing: float = 0.0) -> torch.Tensor:
    if not bool(mask.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[mask], target[mask], label_smoothing=label_smoothing)


LOSS_WEIGHTS = {"stop": 1.0, "shift": 1.4, "slot_count": 1.0,
                "kind": 1.25, "key": 1.35, "shape": 1.0, "end": 1.2,
                "via": 0.7, "duration": 0.9, "wait": 0.6, "zone": 1.0,
                "index": 0.9, "break": 0.5, "ex": 0.4}


def compound_loss(logits: dict[str, torch.Tensor], target: dict[str, torch.Tensor],
                  valid: torch.Tensor, label_smoothing: float = 0.02) -> tuple[torch.Tensor, dict[str, float]]:
    losses: dict[str, torch.Tensor] = {}
    event_mask = valid & (target["stop"] == 0)
    losses["stop"] = masked_ce(logits["stop"], target["stop"], valid)
    losses["shift"] = masked_ce(logits["shift"], target["shift"], event_mask, label_smoothing)
    losses["slot_count"] = masked_ce(logits["slot_count"], target["slot_count"], event_mask)
    for slot in range(MAX_SLOTS):
        slot_mask = event_mask & (target["slot_count"] > slot)
        kind = target[f"kind_{slot}"]
        losses[f"kind_{slot}"] = masked_ce(logits[f"kind_{slot}"], kind, slot_mask, label_smoothing)
        outer = slot_mask & ((kind == KIND_IDS["tap"]) | (kind == KIND_IDS["hold"]) | (kind == KIND_IDS["slide"]))
        slide = slot_mask & (kind == KIND_IDS["slide"])
        sustain = slot_mask & ((kind == KIND_IDS["hold"]) | (kind == KIND_IDS["touch_hold"]) | slide)
        touch = slot_mask & ((kind == KIND_IDS["touch"]) | (kind == KIND_IDS["touch_hold"]))
        masks = {"key": outer, "shape": slide, "end": slide, "via": slide,
                 "duration": sustain, "wait": slide, "zone": touch, "index": touch,
                 "break": slot_mask, "ex": slot_mask}
        for attr, mask in masks.items():
            name = f"{attr}_{slot}"
            losses[name] = masked_ce(logits[name], target[name], mask,
                                     label_smoothing if attr in ("key", "shape", "end", "duration") else 0.0)
    weighted = []
    for name, loss in losses.items():
        prefix = name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name
        weighted.append(loss * LOSS_WEIGHTS.get(prefix, 1.0))
    total = sum(weighted) / max(1, len(weighted))
    # Differentiable ergonomic priors.  These do not replace MiaCode; they
    # reduce probability mass assigned to configurations that will be rejected.
    constraint_terms = []
    invalid = torch.zeros((9, 9), device=valid.device)
    for start in range(1, 9):
        for end in range(1, 9):
            distance = min((start - end) % 8, (end - start) % 8)
            invalid[start, end] = float(distance <= 1)
    for slot in range(MAX_SLOTS):
        p_kind = logits[f"kind_{slot}"].softmax(-1)
        p_key = logits[f"key_{slot}"].softmax(-1)
        p_end = logits[f"end_{slot}"].softmax(-1)
        illegal_route = torch.einsum("bti,ij,btj->bt", p_key, invalid, p_end)
        slide_mass = p_kind[..., KIND_IDS["slide"]]
        constraint_terms.append((illegal_route * slide_mass)[event_mask].mean())
        p_zone = logits[f"zone_{slot}"].softmax(-1)
        p_index = logits[f"index_{slot}"].softmax(-1)
        touch_mass = p_kind[..., KIND_IDS["touch"]] + p_kind[..., KIND_IDS["touch_hold"]]
        noncanonical_center = p_zone[..., 3] * (1.0 - p_index[..., 0]) * touch_mass
        constraint_terms.append(noncanonical_center[event_mask].mean())
    constraint = sum(constraint_terms) / max(1, len(constraint_terms))
    total = total + 0.15 * constraint
    losses["ergonomic_constraint"] = constraint
    return total, {name: float(value.detach()) for name, value in losses.items()}


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
