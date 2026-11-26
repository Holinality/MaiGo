"""Measure one full 0.6 MERT training step on synthetic worst-case shapes.

This is a deployment diagnostic, not a training entry point. It never writes
checkpoints and uses random tensors only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

WORK = Path(__file__).resolve().parents[1]
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from chart_schema_v3 import BOS, VOCAB_SIZE
from context_training_loss import context_loss
from context_transformer_v4 import ContextChartTransformer060, MERTModelConfig
from dataset_v2 import HOP, SR
from learning_profile_v4 import ENHANCED_PROFILE
from sustain_context_v4 import STATE_WIDTH


def run(batch_size, seconds, tokens, steps, bars):
    device = torch.device("cuda")
    config = MERTModelConfig()
    model = ContextChartTransformer060(
        config, learning_profile=ENHANCED_PROFILE
    ).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=.01, fused=True
    )
    audio_frames = max(8, int(seconds * SR / HOP) + 1)
    mert_frames = max(16, int(seconds * 75))

    audio = torch.randn(batch_size, audio_frames, 80, device=device)
    previous = torch.randint(
        3, VOCAB_SIZE, (batch_size, tokens), device=device, dtype=torch.long
    )
    previous[:, 0] = BOS
    target = torch.randint(
        3, VOCAB_SIZE, (batch_size, tokens), device=device, dtype=torch.long
    )
    plan_target = torch.rand(batch_size, bars, 12, device=device)
    rhythm_target = torch.softmax(
        torch.randn(batch_size, bars, 16, device=device), dim=-1
    )
    inputs = dict(
        audio=audio,
        audio_lengths=torch.full((batch_size,), audio_frames, device=device),
        global_audio=torch.randn(batch_size, 8, 80, device=device),
        metadata=torch.rand(batch_size, 5, device=device),
        previous={"token": previous},
        bar_audio=torch.randn(batch_size, bars, 112, device=device),
        bar_lengths=torch.full((batch_size,), bars, device=device),
        chart_type=torch.ones(batch_size, device=device, dtype=torch.long),
        prior_phrase=torch.zeros(batch_size, 0, device=device, dtype=torch.long),
        reference_phrase=torch.zeros(
            batch_size, 0, device=device, dtype=torch.long
        ),
        section_roles=torch.randint(
            0, 11, (batch_size, bars), device=device, dtype=torch.long
        ),
        mert_audio=torch.randn(batch_size, mert_frames, 1024, device=device),
        mert_lengths=torch.full((batch_size,), mert_frames, device=device),
        global_mert=torch.randn(batch_size, 32, 1024, device=device),
        global_mert_lengths=torch.full((batch_size,), 32, device=device),
        mert_bar=torch.randn(batch_size, bars, 1024, device=device),
        mert_bar_lengths=torch.full((batch_size,), bars, device=device),
        sustain_state=torch.randn(batch_size, 1, STATE_WIDTH, device=device),
        sustain_lengths=torch.ones(batch_size, device=device, dtype=torch.long),
    )
    loss_args = dict(
        plan_target=plan_target,
        rhythm_target=rhythm_target,
        plan_valid=torch.ones(batch_size, bars, device=device, dtype=torch.bool),
        forbidden_tokens=torch.zeros(
            batch_size, tokens, VOCAB_SIZE, device=device, dtype=torch.bool
        ),
        bar_audio=inputs["bar_audio"],
        section_roles=inputs["section_roles"],
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    loss_value = None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = model(**inputs)
            loss, _ = context_loss(predictions, target, **loss_args)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - started)
        loss_value = float(loss.detach())
    return dict(
        batch_size=batch_size,
        seconds=seconds,
        tokens=tokens,
        audio_frames=audio_frames,
        mert_frames=mert_frames,
        mert_tokens=(mert_frames + 1) // 2,
        bars=bars,
        parameters=sum(p.numel() for p in model.parameters()),
        step_seconds=timings,
        median_seconds=sorted(timings)[len(timings) // 2],
        peak_allocated_gb=torch.cuda.max_memory_allocated() / 1024 ** 3,
        peak_reserved_gb=torch.cuda.max_memory_reserved() / 1024 ** 3,
        loss=loss_value,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=16.)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--bars", type=int, default=160)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    print(
        json.dumps(
            run(args.batch_size, args.seconds, args.tokens, args.steps, args.bars),
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
