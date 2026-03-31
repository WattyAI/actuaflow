"""Wrapper diagnostics module for Actuarial Diagnostics.

This module exists as a friendly import point for actuarial checks.
"""

from actuaflow.diagnostics.actuarial import (
    actual_vs_expected,
    claim_count_distribution,
    coefficient_stability,
    double_lift_chart,
    loss_ratio_validation,
    minimum_bias_check,
    ActuarialDiagnostics,
)
from actuaflow.types import DiagnosticsResult

__all__ = [
    'actual_vs_expected',
    'double_lift_chart',
    'minimum_bias_check',
    'claim_count_distribution',
    'loss_ratio_validation',
    'coefficient_stability',
    'ActuarialDiagnostics',
    'DiagnosticsResult',
]
