"""Version behavior separately from tensor shapes; exact old resumes stay old."""
LEGACY_PLAN_CONTEXT='reference-plan-v1'
AUDIO_PLAN_CONTEXT='audio-grounded-plan-v2'

def validate_plan_context(policy):
    if policy not in (LEGACY_PLAN_CONTEXT,AUDIO_PLAN_CONTEXT):
        raise ValueError('未知规划音频通路：'+str(policy))
    return policy
