"""Embodied NeuroAI track: closed-loop 2-link arm, NLB'21 Area2_Bump, and finite-sample spectral RSA."""

from .arm2link import inverse_dynamics_2link_features, simulate_bumped_arm_dataset
from .sensorimotor_model import (
    SensorimotorForwardRNN,
    build_sensorimotor_io,
    make_oof_rnn_provider,
)
from ..spectral_rsa import (
    audit_spectral_rsa,
    centered_midranks,
    pairwise_distance_vector,
    partition_covariance_gap,
    row_sum_alignment,
    vertex_hubness_energy,
    vertex_row_sums,
)

__all__ = [
    "SensorimotorForwardRNN",
    "audit_spectral_rsa",
    "build_sensorimotor_io",
    "centered_midranks",
    "inverse_dynamics_2link_features",
    "make_oof_rnn_provider",
    "pairwise_distance_vector",
    "partition_covariance_gap",
    "row_sum_alignment",
    "simulate_bumped_arm_dataset",
    "vertex_hubness_energy",
    "vertex_row_sums",
]
