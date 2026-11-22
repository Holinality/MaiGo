"""Lightweight checkpoint identity for the contextual training objective."""

AUDIO_OBJECTIVE_VERSION='mct-0.4.3-audio-transition-counterfactual-20261010'
ROLE_OBJECTIVE_VERSION='mct-0.4.3-audio-grounded-role-expression-20261020'
OBJECTIVE_VERSION='mct-0.5.0-phrase-articulation-20261122'
LEGACY_OBJECTIVE_VERSION='mct-0.4.1-semantic-section-contrast-20260925'
SUPPORTED_OBJECTIVES=(OBJECTIVE_VERSION,ROLE_OBJECTIVE_VERSION,AUDIO_OBJECTIVE_VERSION,LEGACY_OBJECTIVE_VERSION)

def uses_audio_objective(version):return version in (OBJECTIVE_VERSION,ROLE_OBJECTIVE_VERSION,AUDIO_OBJECTIVE_VERSION)
