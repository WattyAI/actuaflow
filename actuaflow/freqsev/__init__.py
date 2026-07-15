"""Frequency-Severity workflow package."""

from actuaflow.freqsev.aggregate import (
    AggregateModel,
    calculate_premium,
    combine_models,
    premium_waterfall,
)
from actuaflow.freqsev.copula import FrequencySeverityCopula
from actuaflow.freqsev.frequency import FrequencyModel
from actuaflow.freqsev.severity import SeverityModel

__all__ = [
    'AggregateModel',
    'calculate_premium',
    'combine_models',
    'FrequencyModel',
    'FrequencySeverityCopula',
    'premium_waterfall',
    'SeverityModel',
]
