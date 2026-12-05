"""Versioned optional learning inputs; old checkpoint shapes stay intact."""
BASE_PROFILE='audio-context-v1'
ENHANCED_PROFILE='plan-sustain-v1'

def validate_profile(profile):
    if profile not in (BASE_PROFILE,ENHANCED_PROFILE):raise ValueError('未知训练机制：'+str(profile))
    return profile

def require_generation_training(checkpoint):
    """Match the decoder's training prerequisites for UI and direct loads."""
    from plan_context_policy import AUDIO_PLAN_CONTEXT, LEGACY_PLAN_CONTEXT, validate_plan_context
    profile = validate_profile(checkpoint.get('learning_profile') or BASE_PROFILE)
    plan = validate_plan_context(checkpoint.get('plan_context_policy') or LEGACY_PLAN_CONTEXT)
    if profile == ENHANCED_PROFILE and (
            (checkpoint.get('enhanced_updates') or 0) < 1 or
            (checkpoint.get('sustain_active_windows') or 0) < 1):
        raise ValueError('规划/长音模块缺少有效训练。生成前需有跨切片长音的训练样本。')
    if plan == AUDIO_PLAN_CONTEXT and (checkpoint.get('plan_context_updates') or 0) < 1:
        raise ValueError('音频直达规划通路尚未完成训练更新')
    return profile, plan

def teacher_mix(epoch,epochs):
    # Reach predicted-only conditioning for the final quarter of training.
    if epochs<=1:return 0.
    return .5*max(0.,1.-(epoch-1)/max(1.,.75*(epochs-1)))

def initialize_weights(model,checkpoint,profile):
    old=validate_profile(checkpoint.get('learning_profile',BASE_PROFILE))
    if old==ENHANCED_PROFILE and profile==BASE_PROFILE:
        raise ValueError('不能关闭已训练的规划/长音模块；请选择强化训练机制')
    if old==profile:
        model.load_state_dict(checkpoint['model'],strict=True)
        return []
    result=model.load_state_dict(checkpoint['model'],strict=False)
    allowed={name for name in model.state_dict() if name.startswith(('plan_condition.','sustain_projection.','sustain_role.'))}
    if result.unexpected_keys or set(result.missing_keys)!=allowed:
        raise ValueError('仅允许初始化新的规划/长音模块，其他权重不兼容')
    return sorted(allowed)
