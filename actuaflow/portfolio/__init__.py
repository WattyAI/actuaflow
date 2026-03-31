"""Portfolio analysis utilities for ActuaFlow."""

from actuaflow.portfolio.impact import (
    compute_premium_impact,
    factor_sensitivity,
    mix_shift_analysis,
    segment_impact_analysis,
    rate_adequacy_analysis,
)
from actuaflow.portfolio.elasticity import (
    compute_elasticity_curve,
    estimate_demand_elasticity,
    optimal_price,
    retention_curve,
    revenue_optimization,
)
from actuaflow.portfolio.lifetime_value import CustomerLifetimeValue

__all__ = [
    'compute_premium_impact',
    'factor_sensitivity',
    'mix_shift_analysis',
    'segment_impact_analysis',
    'rate_adequacy_analysis',
    'compute_elasticity_curve',
    'estimate_demand_elasticity',
    'optimal_price',
    'retention_curve',
    'revenue_optimization',
    'CustomerLifetimeValue',
]
