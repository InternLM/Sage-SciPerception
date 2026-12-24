"""Unified multi-modality synergistic projector plugin unit."""

from trainkit.modalities.synergistic.projector import (
    AdaptiveGate,
    ModalityBranch,
    ModalitySpec,
    MultiInstrumentFusion,
    ScientificConstraintHead,
    SynergisticProjector,
    parse_modality_specs,
)
from trainkit.modalities.synergistic.routing import (
    EncoderUnfreezeReport,
    apply_encoder_unfreeze_policy,
    apply_synergistic_train_policy,
    build_synergistic,
    collect_pack_routing,
    pad_heterogeneous_states,
)

__all__ = [
    "AdaptiveGate",
    "EncoderUnfreezeReport",
    "ModalityBranch",
    "ModalitySpec",
    "MultiInstrumentFusion",
    "ScientificConstraintHead",
    "SynergisticProjector",
    "apply_encoder_unfreeze_policy",
    "apply_synergistic_train_policy",
    "build_synergistic",
    "collect_pack_routing",
    "pad_heterogeneous_states",
    "parse_modality_specs",
]
