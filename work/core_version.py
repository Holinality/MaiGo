"""Public core identity with explicit aliases for pre-V5 generations."""

CORE_VERSION = 'V5'
BASELINE_ENGINE = 'v5'
TRANSFORMER_ENGINE = 'v5-transformer'
LEGACY_ENGINE_ALIASES = {
    'v4': BASELINE_ENGINE,
    'v4-transformer': TRANSFORMER_ENGINE,
}


def normalize_engine(engine):
    value = str(engine or BASELINE_ENGINE)
    return LEGACY_ENGINE_ALIASES.get(value, value)


def is_current_engine(engine):
    return normalize_engine(engine) in (BASELINE_ENGINE, TRANSFORMER_ENGINE)


def is_any_generation_engine(engine):
    return normalize_engine(engine) in (BASELINE_ENGINE, TRANSFORMER_ENGINE)
