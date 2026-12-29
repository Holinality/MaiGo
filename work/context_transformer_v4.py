"""Experimental V4 event Transformer, separate from the retrieval-only planner.

References are optional context, never copied into output. Previous phrases
must precede the target; validation references must come from training songs.
Existing V3 checkpoints and the default GUI pipeline are not silently changed.
"""
from dataclasses import dataclass
import torch
from torch import nn
from app_version import VERSION
from model_v2 import ModelConfig
from musical_model import MusicalChartTransformer
from chart_schema_v3 import BOS, VOCAB_SIZE


@dataclass
class MERTModelConfig(ModelConfig):
    mert_features: int = 1024
    mert_rate: int = 75

class ContextChartTransformer(MusicalChartTransformer):
    architecture = 'mct-context-event-transformer-0.4.1-semantic'
    release_version = '0.4.1'

    def __init__(self, config, learning_profile='audio-context-v1',audio_padding_policy='batch-padded-v1',plan_context_policy='reference-plan-v1'):
        super().__init__(config)
        from audio_padding_v4 import validate_audio_policy
        self.audio_padding_policy=validate_audio_policy(audio_padding_policy)
        from plan_context_policy import validate_plan_context
        self.plan_context_policy=validate_plan_context(plan_context_policy)
        from learning_profile_v4 import validate_profile,ENHANCED_PROFILE
        self.learning_profile=validate_profile(learning_profile)
        d = config.d_model
        if self.learning_profile==ENHANCED_PROFILE:
            from sustain_context_v4 import STATE_WIDTH
            self.plan_condition=nn.Sequential(nn.Linear(12,d),nn.GELU(),nn.LayerNorm(d))
            self.sustain_projection=nn.Linear(STATE_WIDTH,d)
            self.sustain_role=nn.Embedding(1,d)
        self.chart_type_embedding = nn.Embedding(2, d)
        self.section_role_embedding = nn.Embedding(11, d)
        self.context_role = nn.Embedding(2, d)
        self.context_embedding = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        self.phrase_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d, config.nhead, config.dim_ff, config.dropout, batch_first=True,
            norm_first=True, activation='gelu'), 2, norm=nn.LayerNorm(d))
        self.context_attention = nn.MultiheadAttention(d, config.nhead, dropout=config.dropout, batch_first=True)
        self.context_norm = nn.LayerNorm(d)

    def encode_audio(self,audio,audio_lengths,global_audio,metadata):
        from audio_padding_v4 import DUAL_LENGTH_AWARE_AUDIO,LEGACY_AUDIO,local_features
        if self.audio_padding_policy==LEGACY_AUDIO:
            return super().encode_audio(audio,audio_lengths,global_audio,metadata)
        memory,padding=local_features(self.audio_frontend,audio,audio_lengths,
                                     uniform_fast_path=self.audio_padding_policy==DUAL_LENGTH_AWARE_AUDIO)
        memory=self.audio_encoder(self.audio_pos(memory),src_key_padding_mask=padding)
        meta_token=self.metadata(metadata).unsqueeze(1)
        global_memory=self.global_encoder(self.audio_pos(self.global_proj(global_audio)))
        prefix_padding=torch.zeros(len(audio),1+global_memory.shape[1],device=audio.device,dtype=torch.bool)
        return torch.cat((meta_token,global_memory,memory),dim=1),torch.cat((prefix_padding,padding),dim=1)

    def phrase_memory(self, tokens, role):
        # BOS ensures an empty preceding phrase/reference has one unmasked key.
        start = torch.full((len(tokens), 1), BOS, dtype=torch.long, device=tokens.device)
        tokens = torch.cat((start, tokens), dim=1)
        padding = tokens.eq(0)
        values = self.event_pos(self.context_embedding(tokens) + self.context_role.weight[role])
        values = self.phrase_encoder(values, src_key_padding_mask=padding)
        return values, padding

    def encode_context(self, audio, audio_lengths, global_audio, metadata, bar_audio,
                       bar_lengths, chart_type, prior_phrase, reference_phrase, section_roles,
                       sustain_state=None,sustain_lengths=None,plan_target=None,plan_valid=None,plan_teacher_mix=0.,
                       _host_checked=False):
        if not _host_checked and (chart_type.dtype != torch.long or chart_type.ndim != 1 or torch.any((chart_type < 0) | (chart_type > 2))):
            raise ValueError('chart_type must be 0=standard, 1=DX or 2=unknown for weak-label training')
        if not _host_checked and (section_roles.dtype != torch.long or section_roles.shape!=bar_audio.shape[:2] or torch.any((section_roles<0)|(section_roles>=11))):
            raise ValueError('section_roles must be one semantic role per musical bar')
        memory, padding, _ = self.encode_multiscale_memory(
            audio, audio_lengths, global_audio, metadata, bar_audio, bar_lengths)
        # Type conditions audio/planning context and is also an explicit key.
        # Unknown community charts have no SD/DX supervision. Use a neutral
        # zero type token, without expanding the checkpoint embedding shape.
        type_token = (self.chart_type_embedding(chart_type.clamp(max=1)) *
                      chart_type.ne(2)[:, None])[:, None, :]
        memory = memory + type_token
        prior, prior_pad = self.phrase_memory(prior_phrase, 0)
        reference, reference_pad = self.phrase_memory(reference_phrase, 1)
        context = torch.cat((type_token, prior, reference), dim=1)
        context_padding = torch.cat((torch.zeros_like(chart_type[:, None], dtype=torch.bool),
                                     prior_pad, reference_pad), dim=1)
        from learning_profile_v4 import ENHANCED_PROFILE
        enhanced=self.learning_profile==ENHANCED_PROFILE
        if enhanced:
            from sustain_context_v4 import STATE_WIDTH
            if sustain_state is None or sustain_lengths is None:
                raise ValueError('强化模型必须提供长音状态，空状态需显式传零')
            if sustain_state.ndim!=3 or sustain_state.shape[0]!=len(audio) or sustain_state.shape[2]!=STATE_WIDTH:
                raise ValueError('长音状态形状不匹配')
            state_padding=torch.arange(sustain_state.shape[1],device=audio.device)[None,:]>=sustain_lengths[:,None]
            state=self.sustain_projection(sustain_state)+self.sustain_role.weight[0]
            context=torch.cat((context,state),dim=1)
            context_padding=torch.cat((context_padding,state_padding),dim=1)
        elif sustain_state is not None or plan_target is not None:
            raise ValueError('旧训练机制不能接收新增条件')
        # Context influences the musical plan as well as token decoding.
        bars = memory[:, -bar_audio.shape[1]:] + self.section_role_embedding(section_roles)
        from plan_context_policy import AUDIO_PLAN_CONTEXT
        keys,key_padding=context,context_padding
        if self.plan_context_policy==AUDIO_PLAN_CONTEXT:
            # The old plan used bar summaries and phrase text, but never the
            # frame/global audio encoder. Hybrid export reads this head, not
            # token logits; audio must therefore influence the head directly.
            audio_memory=memory[:,:-bar_audio.shape[1]]
            keys=torch.cat((audio_memory,context),dim=1)
            key_padding=torch.cat((padding[:,:-bar_audio.shape[1]],context_padding),dim=1)
        update, _ = self.context_attention(bars, keys, keys, key_padding_mask=key_padding, need_weights=False)
        refined = self.context_norm(bars + update)
        plan, rhythm = self.plan_head(refined), self.rhythm_head(refined)
        memory = torch.cat((memory[:, :-bar_audio.shape[1]], refined, context), dim=1)
        padding = torch.cat((padding, context_padding), dim=1)
        if enhanced:
            values=plan
            if plan_target is not None:
                if not self.training:raise ValueError('验证/生成不能使用真实规划目标')
                if plan_target.shape!=plan.shape or plan_valid is None:raise ValueError('真实规划目标形状不匹配')
                if not 0<=float(plan_teacher_mix)<=1:raise ValueError('规划混合比例无效')
                mix=float(plan_teacher_mix)*plan_valid.bool()[:,:,None]
                values=plan*(1-mix)+plan_target.detach().to(plan.dtype)*mix
            # PLAN_FIELDS overlap; Hold/Touch shares are not a categorical softmax.
            values=torch.cat((values[:,:,:2].clamp(0,4),values[:,:,2:6].clamp(0,1),
                              values[:,:,6:7].clamp(0,4),values[:,:,7:].clamp(0,1)),dim=-1)
            plan_tokens=self.plan_condition(values)
            bar_padding=torch.arange(bar_audio.shape[1],device=audio.device)[None,:]>=bar_lengths[:,None]
            memory=torch.cat((memory,plan_tokens),dim=1);padding=torch.cat((padding,bar_padding),dim=1)
        return memory, padding, plan, rhythm

    def forward(self, audio, audio_lengths, global_audio, metadata, previous, bar_audio,
                bar_lengths, chart_type, prior_phrase, reference_phrase, section_roles, previous_padding=None,
                sustain_state=None,sustain_lengths=None,plan_target=None,plan_valid=None,plan_teacher_mix=0.):
        memory, padding, plan, rhythm = self.encode_context(
            audio, audio_lengths, global_audio, metadata, bar_audio, bar_lengths,
            chart_type, prior_phrase, reference_phrase, section_roles,sustain_state,sustain_lengths,plan_target,plan_valid,plan_teacher_mix)
        return dict(**self.decode_events(memory, padding, previous, previous_padding), plan=plan, rhythm=rhythm)


class ContextChartTransformer043(ContextChartTransformer):
    """0.4.3 has a distinct bar-audio input and checkpoint identity.

    Frame-level audio remains 80 channels. Only the bar planner receives the
    32 ordered quarter-bar features; 0.4.1 weights cannot be loaded silently.
    """
    architecture = 'mct-context-event-transformer-0.4.3-multiscale'
    release_version = '0.4.3'

    def __init__(self, config,learning_profile='audio-context-v1',audio_padding_policy='batch-padded-v1',plan_context_policy='reference-plan-v1'):
        super().__init__(config,learning_profile,audio_padding_policy,plan_context_policy)
        from musical_structure import MULTISCALE_AUDIO_WIDTH
        self.bar_project=nn.Linear(MULTISCALE_AUDIO_WIDTH,config.d_model)


class ContextChartTransformer060(ContextChartTransformer043):
    """Dual-stream native + MERT model with aligned semantic memory."""
    architecture = 'mct-context-event-transformer-0.6.0-mert'
    release_version = VERSION

    def __init__(self, config, learning_profile='audio-context-v1',
                 audio_padding_policy='batch-padded-v1',
                 plan_context_policy='reference-plan-v1'):
        if not isinstance(config, MERTModelConfig):
            raise ValueError('0.6 MERT architecture requires MERTModelConfig')
        from mert_audio import FEATURE_RATE, HIDDEN_SIZE
        if config.mert_features != HIDDEN_SIZE or config.mert_rate != int(FEATURE_RATE):
            raise ValueError('0.6 MERT architecture requires 1024 features at 75 Hz')
        super().__init__(config, learning_profile, audio_padding_policy, plan_context_policy)
        d = config.d_model
        self.mert_frontend = nn.Sequential(
            nn.Conv1d(config.mert_features, d, 5, stride=2, padding=2),
            nn.GELU(),
            nn.GroupNorm(8, d),
        )
        mert_layer = nn.TransformerEncoderLayer(
            d, config.nhead, config.dim_ff, config.dropout, batch_first=True,
            norm_first=True, activation='gelu')
        self.mert_encoder = nn.TransformerEncoder(mert_layer, 2, norm=nn.LayerNorm(d))
        self.mert_global_project = nn.Linear(config.mert_features, d)
        global_layer = nn.TransformerEncoderLayer(
            d, config.nhead, config.dim_ff, config.dropout, batch_first=True,
            norm_first=True, activation='gelu')
        self.mert_global_encoder = nn.TransformerEncoder(global_layer, 1, norm=nn.LayerNorm(d))
        self.mert_bar_project = nn.Sequential(
            nn.LayerNorm(config.mert_features),
            nn.Linear(config.mert_features, d),
            nn.GELU(),
            nn.LayerNorm(d),
        )
        bar_layer = nn.TransformerEncoderLayer(
            d, config.nhead, config.dim_ff, config.dropout, batch_first=True,
            norm_first=True, activation='gelu')
        self.mert_bar_encoder = nn.TransformerEncoder(
            bar_layer, 1, norm=nn.LayerNorm(d))
        self.mert_plan_probe = nn.Linear(d, 12)
        self.mert_rhythm_probe = nn.Linear(d, 16)
        self.mert_local_plan_gate = nn.Parameter(torch.zeros(1))
        self.phrase_plan_embedding = nn.Embedding(8, 12)
        self.phrase_rhythm_embedding = nn.Embedding(8, 16)
        nn.init.zeros_(self.phrase_plan_embedding.weight)
        nn.init.zeros_(self.phrase_rhythm_embedding.weight)
        self.mert_plan_bias = nn.Linear(d, 12)
        self.mert_rhythm_bias = nn.Linear(d, 16)
        nn.init.zeros_(self.mert_plan_bias.weight)
        nn.init.zeros_(self.mert_plan_bias.bias)
        nn.init.zeros_(self.mert_rhythm_bias.weight)
        nn.init.zeros_(self.mert_rhythm_bias.bias)

    @staticmethod
    def _lengths(lengths, stride=1):
        return (lengths + stride - 1) // stride

    def _encode_song_mert(self, global_mert, global_mert_lengths, mert_bar, mert_bar_lengths):
        from audio_padding_v4 import DUAL_LENGTH_AWARE_AUDIO
        global_mert = global_mert.float()
        global_positions = torch.arange(
            global_mert.size(1), device=global_mert.device).unsqueeze(0)
        global_lengths = global_mert_lengths.long().clamp(max=global_mert.size(1))
        global_padding = global_positions >= global_lengths[:, None]
        if self.audio_padding_policy == DUAL_LENGTH_AWARE_AUDIO:
            global_mert = global_mert.masked_fill(global_padding[:, :, None], 0.)
        global_values = self.mert_global_project(global_mert)
        global_values = self.mert_global_encoder(
            self.audio_pos(global_values), src_key_padding_mask=global_padding)
        summary = global_values.masked_fill(
            global_padding[:, :, None], 0).sum(1) / global_lengths[:, None].clamp_min(1)
        if mert_bar is None or mert_bar_lengths is None:
            raise ValueError('0.6 MERT model requires chart-bar-aligned MERT features')
        if mert_bar.ndim != 3 or mert_bar.shape[2] != self.config.mert_features:
            raise ValueError('Chart-bar MERT tensor shape mismatch')
        mert_bar_lengths = mert_bar_lengths.long().clamp(max=mert_bar.size(1))
        bar_positions = torch.arange(
            mert_bar.size(1), device=mert_bar.device).unsqueeze(0)
        bar_padding = bar_positions >= mert_bar_lengths[:, None]
        if self.audio_padding_policy == DUAL_LENGTH_AWARE_AUDIO:
            mert_bar = mert_bar.masked_fill(bar_padding[:, :, None], 0.)
        aligned_bars = self.mert_bar_project(mert_bar.float())
        aligned_bars = self.mert_bar_encoder(
            self.audio_pos(aligned_bars), src_key_padding_mask=bar_padding)
        return global_values, global_padding, summary, aligned_bars, bar_padding

    def _mert_plan_terms(self, summary, aligned_bars):
        phase = torch.arange(aligned_bars.size(1), device=aligned_bars.device) % 8
        return (self.mert_plan_probe(aligned_bars), self.phrase_plan_embedding(phase)[None],
                self.mert_plan_bias(summary)[:, None, :])

    def _apply_mert_plan(self, plan, terms):
        bar_term, phase_term, song_term = terms
        if bar_term.shape[:2] != plan.shape[:2]:
            raise ValueError('Chart-bar MERT features must align one-to-one with plan bars')
        gate = torch.tanh(self.mert_local_plan_gate).to(plan.dtype)
        return plan + gate * bar_term.to(plan.dtype) + phase_term.to(plan.dtype) + song_term.to(plan.dtype)

    def prepare_mert_plan(self, global_mert, global_mert_lengths, mert_bar, mert_bar_lengths):
        """Compute the plan's MERT terms once for the song and its current bar clock."""
        _, _, summary, aligned_bars, _ = self._encode_song_mert(
            global_mert, global_mert_lengths, mert_bar, mert_bar_lengths)
        return self._mert_plan_terms(summary, aligned_bars)

    def prepare_mert_heads(self, global_mert, global_mert_lengths, mert_bar, mert_bar_lengths):
        """Share one song encoder pass across both heads and all local windows."""
        _, _, summary, aligned_bars, _ = self._encode_song_mert(
            global_mert, global_mert_lengths, mert_bar, mert_bar_lengths)
        phase = torch.arange(aligned_bars.size(1), device=aligned_bars.device) % 8
        rhythm_terms = (self.mert_rhythm_probe(aligned_bars),
                        self.phrase_rhythm_embedding(phase)[None],
                        self.mert_rhythm_bias(summary)[:, None, :])
        return self._mert_plan_terms(summary, aligned_bars), rhythm_terms

    def predict_mert_probe(self, global_mert, global_mert_lengths, mert_bar, mert_bar_lengths):
        """Score a shifted bar sequence using only the two streams that feed this probe."""
        _, _, summary, aligned_bars, _ = self._encode_song_mert(
            global_mert, global_mert_lengths, mert_bar, mert_bar_lengths)
        return self.mert_plan_probe(aligned_bars) + self.mert_plan_bias(summary)[:, None, :]

    def predict_native_probe(self, audio, audio_lengths, global_audio, metadata, bar_audio,
                             bar_lengths, chart_type, prior_phrase, reference_phrase, section_roles,
                             mert_audio=None, mert_lengths=None, global_mert=None,
                             global_mert_lengths=None, mert_bar=None, mert_bar_lengths=None,
                             **kwargs):
        """Read the fused plan without the MERT-local event-memory branch.

        This is an opt-in API for future native-bar counterfactual evaluations.
        It keeps all native/phrase/global/bar inputs that actually feed plan,
        and does not cache tensors from another forward. With dropout disabled
        the output and gradients match encode_context(...)[2]. During training,
        skipping the unused local branch changes dropout RNG consumption, so
        an in-progress run must retain its original full-encoder path.
        """
        _, _, plan, _ = super().encode_context(
            audio, audio_lengths, global_audio, metadata, bar_audio, bar_lengths,
            chart_type, prior_phrase, reference_phrase, section_roles, **kwargs)
        # Preserve the full encoder's optional global-feature fallback. The
        # local features are otherwise deliberately not read by this head.
        if global_mert is None:
            if mert_audio is None or mert_lengths is None:
                raise ValueError('MERT plan probe requires explicit global or fallback local features')
            global_mert, global_mert_lengths = mert_audio, mert_lengths
        terms = self.prepare_mert_plan(
            global_mert, global_mert_lengths, mert_bar, mert_bar_lengths)
        return self._apply_mert_plan(plan, terms)

    def predict_plan(self, mert_plan, **inputs):
        """Read a local plan window without building its MERT event memory."""
        _, _, plan, _ = super().encode_context(**inputs)
        return self._apply_mert_plan(plan, mert_plan)

    def _read_head(self, native, terms, guidance, name):
        batch, bars, width = native.shape
        expected = ((batch,bars,width), (1,bars,width), (batch,1,width))
        if (not isinstance(terms, tuple) or len(terms) != 3 or
                any(not isinstance(t, torch.Tensor) or t.shape != size or t.device != native.device
                    for t,size in zip(terms,expected))):
            raise ValueError(f'MERT terms do not match the {width}-channel head and its bar clock')
        # Both heads use the same trained local gate and add the phase and
        # song biases in this order. The rhythm head still contains logits.
        fused = self._apply_mert_plan(native, terms)
        if guidance is None:
            return fused
        try:
            bias = torch.as_tensor(guidance, device=fused.device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f'{name} must be a floating-point tensor') from exc
        if (batch != 1 or bias.shape != fused.shape or bias.layout != torch.strided or
                not bias.is_floating_point()):
            raise ValueError(f'{name} must have floating-point shape [1, {bars}, {width}]')
        bias = bias.to(dtype=fused.dtype)
        if not torch.isfinite(bias).all():
            raise ValueError(f'{name} must be finite at model precision')
        return fused + bias

    def predict_heads(self, terms, *, bar_guidance=None, rhythm_guidance=None, **inputs):
        """Read the fused plan and rhythm logits without building event-only MERT memory.

        Use terms from prepare_mert_heads on the same song and bar clock in
        evaluation mode. Guidance applies to this window only, after fusion.
        """
        if not isinstance(terms, tuple) or len(terms) != 2:
            raise ValueError('Expected paired plan and rhythm MERT terms')
        _, _, plan, rhythm = super().encode_context(**inputs)
        return (self._read_head(plan, terms[0], bar_guidance, 'bar_guidance'),
                self._read_head(rhythm, terms[1], rhythm_guidance, 'rhythm_guidance'))

    def encode_context(self, audio, audio_lengths, global_audio, metadata, bar_audio,
                       bar_lengths, chart_type, prior_phrase, reference_phrase, section_roles,
                       mert_audio=None, mert_lengths=None, global_mert=None,
                       global_mert_lengths=None, mert_bar=None,
                       mert_bar_lengths=None, return_mert_probe=False,
                       **kwargs):
        memory, padding, plan, rhythm = super().encode_context(
            audio, audio_lengths, global_audio, metadata, bar_audio, bar_lengths,
            chart_type, prior_phrase, reference_phrase, section_roles, **kwargs)
        if mert_audio is None or mert_lengths is None:
            raise ValueError('0.6 MERT model requires local MERT features')
        mert_audio = mert_audio.float()
        if mert_audio.ndim != 3 or mert_audio.shape[2] != self.config.mert_features:
            raise ValueError('Local MERT tensor shape mismatch')
        from audio_padding_v4 import DUAL_LENGTH_AWARE_AUDIO, local_features
        if self.audio_padding_policy == DUAL_LENGTH_AWARE_AUDIO:
            projected, local_padding = local_features(
                self.mert_frontend, mert_audio, mert_lengths, uniform_fast_path=True)
        else:
            projected = self.mert_frontend(mert_audio.transpose(1, 2)).transpose(1, 2)
            local_lengths = self._lengths(mert_lengths.long(), 2).clamp(max=projected.size(1))
            positions = torch.arange(projected.size(1), device=projected.device).unsqueeze(0)
            local_padding = positions >= local_lengths[:, None]
        local = self.mert_encoder(
            self.audio_pos(projected), src_key_padding_mask=local_padding)
        if global_mert is None:
            global_mert = mert_audio
            global_mert_lengths = mert_lengths
        global_values, global_padding, summary, aligned_bars, bar_padding = self._encode_song_mert(
            global_mert, global_mert_lengths, mert_bar, mert_bar_lengths)
        plan_terms = self._mert_plan_terms(summary, aligned_bars)
        plan = self._apply_mert_plan(plan, plan_terms)
        mert_rhythm_local = self.mert_rhythm_probe(aligned_bars)
        local_gate = torch.tanh(self.mert_local_plan_gate).to(plan.dtype)
        rhythm = rhythm + local_gate * mert_rhythm_local.to(rhythm.dtype)
        global_rhythm_bias = self.mert_rhythm_bias(summary).to(rhythm.dtype)[:, None, :]
        phrase_phase = torch.arange(
            plan.size(1), device=plan.device, dtype=torch.long) % 8
        rhythm = rhythm + self.phrase_rhythm_embedding(phrase_phase).to(rhythm.dtype)[None]
        rhythm = rhythm + global_rhythm_bias
        memory = torch.cat((memory, local, global_values, aligned_bars), dim=1)
        padding = torch.cat(
            (padding, local_padding, global_padding, bar_padding), dim=1)
        if return_mert_probe:
            mert_plan_local, _, global_plan_bias = plan_terms
            return (memory, padding, plan, rhythm,
                    mert_plan_local + global_plan_bias.to(plan.dtype),
                    mert_rhythm_local + global_rhythm_bias)
        return memory, padding, plan, rhythm

    def forward(self, audio, audio_lengths, global_audio, metadata, previous,
                bar_audio, bar_lengths, chart_type, prior_phrase, reference_phrase,
                section_roles, mert_audio, mert_lengths, global_mert,
                global_mert_lengths, mert_bar, mert_bar_lengths,
                previous_padding=None, **kwargs):
        memory, padding, plan, rhythm, mert_plan, mert_rhythm = self.encode_context(
            audio, audio_lengths, global_audio, metadata, bar_audio, bar_lengths,
            chart_type, prior_phrase, reference_phrase, section_roles,
            mert_audio=mert_audio, mert_lengths=mert_lengths, global_mert=global_mert,
            global_mert_lengths=global_mert_lengths, mert_bar=mert_bar,
            mert_bar_lengths=mert_bar_lengths, return_mert_probe=True, **kwargs)
        return dict(**self.decode_events(memory, padding, previous, previous_padding),
                    plan=plan, rhythm=rhythm, mert_plan=mert_plan,
                    mert_rhythm=mert_rhythm)
