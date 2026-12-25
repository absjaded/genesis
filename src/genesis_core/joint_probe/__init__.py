"""Bounded-capacity joint representation probe and dataset-agnostic pair auditing."""

from .audit_pair import audit_pair, check_capacity_contract, verify_no_target_leakage
from .audit_triad import audit_triad
from .constructors import (
    AdaptiveTensionConstructor,
    BaseConstructor,
    ConcatConstructor,
    ConsensusBarycenterConstructor,
    ConsensusCCAConstructor,
    LocalGateNullConstructor,
    SingleViewConstructor,
    TensionSubstrateConstructor,
    build_constructor_suite,
)
from .synthetic import generate_orc2_regime, run_orc2_suite

__all__ = [
    "AdaptiveTensionConstructor",
    "BaseConstructor",
    "ConcatConstructor",
    "ConsensusBarycenterConstructor",
    "ConsensusCCAConstructor",
    "LocalGateNullConstructor",
    "SingleViewConstructor",
    "TensionSubstrateConstructor",
    "audit_pair",
    "audit_triad",
    "build_constructor_suite",
    "check_capacity_contract",
    "generate_orc2_regime",
    "run_orc2_suite",
    "verify_no_target_leakage",
]
