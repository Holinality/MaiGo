"""Experimental V4 event Transformer, separate from the retrieval-only planner.

References are optional context, never copied into output. Previous phrases
must precede the target; validation references must come from training songs.
Existing V3 checkpoints and the default GUI pipeline are not silently changed.
"""
import torch
from torch import nn
from musical_model import MusicalChartTransformer
from chart_schema_v3 import BOS, VOCAB_SIZE

class ContextChartTransformer(MusicalChartTransformer):
    architecture = 'mct-context-event-transformer-0.4.1-semantic'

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
        from audio_padding_v4 import LEGACY_AUDIO,local_features
        if self.audio_padding_policy==LEGACY_AUDIO:
            return super().encode_audio(audio,audio_lengths,global_audio,metadata)
        memory,padding=local_features(self.audio_frontend,audio,audio_lengths)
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
                       sustain_state=None,sustain_lengths=None,plan_target=None,plan_valid=None,plan_teacher_mix=0.):
        if chart_type.dtype != torch.long or chart_type.ndim != 1 or torch.any((chart_type < 0) | (chart_type > 2)):
            raise ValueError('chart_type must be 0=standard, 1=DX or 2=unknown for weak-label training')
        if section_roles.dtype != torch.long or section_roles.shape!=bar_audio.shape[:2] or torch.any((section_roles<0)|(section_roles>=11)):
            raise ValueError('section_roles must be one semantic role per musical bar')
        memory, padding, plan, rhythm = super().encode_context(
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

    def __init__(self, config,learning_profile='audio-context-v1',audio_padding_policy='batch-padded-v1',plan_context_policy='reference-plan-v1'):
        super().__init__(config,learning_profile,audio_padding_policy,plan_context_policy)
        from musical_structure import MULTISCALE_AUDIO_WIDTH
        self.bar_project=nn.Linear(MULTISCALE_AUDIO_WIDTH,config.d_model)
