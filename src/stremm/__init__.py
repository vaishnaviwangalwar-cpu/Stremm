"""Stremm: gated, validated model updates from data streams without serving interruption.

Adapter contract, shared encoder, versioned serving pointer, append-only registry, gate,
shadow trainer, validator, rollback, operator controls, and an evaluation harness.
"""

from .adapter import (
    AdapterContractError,
    BoundedAdapter,
    ModelAdapter,
    clip_loss,
    supports_fit,
    supports_fresh,
    supports_uncertainty,
    supports_update,
    validate_contract,
)
from .budget import BudgetController
from .config import Config
from .encoder import Encoder, EncoderVersionMismatch, IdentityEncoder, require_same_encoder
from .gate import Gate, GateScore, NoveltyReference
from .ingestion import Ingestion, Item, ReplayReservoir
from .registry import ArtifactStore, Registry
from .runtime import Runtime
from .serving import Prediction, Predictor, ServedModel, ServingPointer
from .streams import sea_stream, sea_stream_gradual
from .trainer import InlineTrainer, ShadowTrainer
from .validator import (
    BlockBootstrapTest,
    MeanOnlyTest,
    PairedHoeffdingTest,
    RollbackResult,
    ValidationResult,
    ValidationSetError,
    Validator,
    default_validation_size,
    delta_for_decision,
    hoeffding_radius,
    minimum_validation_size,
)

__all__ = [
    "AdapterContractError",
    "ArtifactStore",
    "BlockBootstrapTest",
    "BoundedAdapter",
    "BudgetController",
    "Config",
    "Encoder",
    "EncoderVersionMismatch",
    "Gate",
    "GateScore",
    "IdentityEncoder",
    "InlineTrainer",
    "Ingestion",
    "Item",
    "MeanOnlyTest",
    "ModelAdapter",
    "NoveltyReference",
    "PairedHoeffdingTest",
    "Prediction",
    "Predictor",
    "Registry",
    "ReplayReservoir",
    "RollbackResult",
    "Runtime",
    "ServedModel",
    "ServingPointer",
    "ShadowTrainer",
    "ValidationResult",
    "ValidationSetError",
    "Validator",
    "clip_loss",
    "default_validation_size",
    "delta_for_decision",
    "hoeffding_radius",
    "minimum_validation_size",
    "require_same_encoder",
    "sea_stream",
    "sea_stream_gradual",
    "supports_fit",
    "supports_fresh",
    "supports_uncertainty",
    "supports_update",
    "validate_contract",
]
__version__ = "0.3.0"
