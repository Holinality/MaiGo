"""Versioned checker adapter; never rewrites the external engine's config."""
POLICY = 'maimuri-mct041-collision-overlay-x2'


def apply_policy(core, judge):
    # Always derive from config, not previously patched values (batch audits).
    collision = core.JUDGE_TPF * core.obj['collide_threshold'] * 2
    overlay = core.JUDGE_TPF * core.obj['overlay_threshold'] * 2
    for module in (core, judge):
        module.COLLIDE_THRESHOLD = collision
        module.COLLIDE_EXTRA_DELTA = collision - core.TAP_AVAILABLE
        module.OVERLAY_THRESHOLD = overlay
    return dict(policy=POLICY, collision_ms=collision/core.JUDGE_TPS*1000,
                overlay_ms=overlay/core.JUDGE_TPS*1000,
                multi_touch='dynamic hand_count > 2; unchanged physical model')
