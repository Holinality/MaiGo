"""Versioned optional learning inputs; old checkpoint shapes stay intact."""
BASE_PROFILE='audio-context-v1'
ENHANCED_PROFILE='plan-sustain-v1'

def validate_profile(profile):
    if profile not in (BASE_PROFILE,ENHANCED_PROFILE):raise ValueError('未知训练机制：'+str(profile))
    return profile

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
