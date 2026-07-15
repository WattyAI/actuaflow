"""Tests for FrequencySeverityCopula."""

import numpy as np
import pandas as pd
import pytest

from actuaflow.freqsev.copula import FrequencySeverityCopula


class TestFrequencySeverityCopula:
    def test_fit_and_dependence_summary(self):
        data = pd.DataFrame({
            'claim_count': [0, 1, 2, 3, 4, 5],
            'severity': [100, 120, 115, 130, 150, 170],
        })

        copula = FrequencySeverityCopula(copula_type='gaussian')
        copula.fit(data, freq_col='claim_count', sev_col='severity')

        summary = copula.dependence_summary()

        assert summary['copula_type'] == 'gaussian'
        assert summary['n_obs'] == len(data)
        assert 'spearman_rho' in summary
        assert 'tail_rho' in summary
        assert 'independence_pvalue' in summary
        assert 'alert' in summary
        assert copula.fitted_ is True

    def test_simulate_returns_valid_dataframe(self):
        data = pd.DataFrame({
            'claim_count': [0, 1, 2, 3, 4, 5],
            'severity': [100, 120, 115, 130, 150, 170],
        })

        copula = FrequencySeverityCopula(copula_type='gaussian')
        copula.fit(data, freq_col='claim_count', sev_col='severity')

        simulated = copula.simulate(n_sim=1000, random_state=42)

        assert isinstance(simulated, pd.DataFrame)
        assert set(simulated.columns) == {'frequency', 'severity', 'aggregate'}
        assert len(simulated) == 1000
        assert (simulated['frequency'] >= 0).all()
        assert (simulated['severity'] >= 0).all()
        assert (simulated['aggregate'] >= 0).all()

    def test_expected_aggregate_uses_simulation(self):
        data = pd.DataFrame({
            'claim_count': [0, 1, 2, 3, 4, 5],
            'severity': [100, 120, 115, 130, 150, 170],
        })

        copula = FrequencySeverityCopula(copula_type='gaussian')
        copula.fit(data, freq_col='claim_count', sev_col='severity')

        expected = copula.expected_aggregate(n_policies=2, n_sim=1000, random_state=42)

        assert expected['n_policies'] == 2
        assert expected['expected_frequency_per_policy'] >= 0
        assert expected['expected_severity_per_policy'] >= 0
        assert expected['expected_aggregate_per_policy'] >= 0
        assert expected['expected_aggregate_total'] == expected['expected_aggregate_per_policy'] * 2

    def test_independence_copula_has_zero_rho(self):
        data = pd.DataFrame({
            'claim_count': [0, 1, 2, 3, 4, 5],
            'severity': [100, 120, 115, 130, 150, 170],
        })

        copula = FrequencySeverityCopula(copula_type='independence')
        copula.fit(data, freq_col='claim_count', sev_col='severity')

        assert copula._copula_rho == 0.0
        assert copula.independence_pvalue_ is not None

    def test_weighted_fit_uses_weights(self):
        data = pd.DataFrame({
            'claim_count': [0, 1, 2, 3, 4, 5],
            'severity': [100, 120, 115, 130, 150, 170],
            'weight': [1, 2, 1, 1, 3, 2],
        })

        copula = FrequencySeverityCopula(copula_type='gaussian')
        copula.fit(data, freq_col='claim_count', sev_col='severity', weight_col='weight')

        assert copula._data is not None
        assert copula._data['weight'].equals(data['weight'])
        assert copula.fitted_ is True

    def test_invalid_data_raises(self):
        copula = FrequencySeverityCopula(copula_type='gaussian')

        with pytest.raises(ValueError):
            copula.fit(pd.DataFrame(), freq_col='claim_count', sev_col='severity')
