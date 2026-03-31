import pytest
import numpy as np
import pandas as pd

from actuaflow.diagnostics.actuarial import (
    actual_vs_expected,
    claim_count_distribution,
    coefficient_stability,
    double_lift_chart,
    loss_ratio_validation,
    minimum_bias_check,
    ActuarialDiagnostics,
)
from actuaflow.glm.models import FrequencyGLM


class TestActuarialDiagnosticsFunctions:
    def test_actual_vs_expected(self, sample_frequency_data):
        data = sample_frequency_data.copy()
        model = FrequencyGLM(family='poisson', link='log')
        model.fit(data, 'claim_count ~ age_group', offset='exposure')

        result = actual_vs_expected(
            model=model,
            data=data,
            actual_col='claim_count',
            segment_cols='age_group',
            exposure_col='exposure'
        )

        assert 'detail' in result
        assert 'overall' in result
        assert 'segments' in result
        assert result['overall']['n'] == len(data)

    def test_double_lift_chart(self, sample_frequency_data):
        data = sample_frequency_data.copy()
        model_a = FrequencyGLM(family='poisson', link='log')
        model_b = FrequencyGLM(family='poisson', link='log')

        model_a.fit(data, 'claim_count ~ age_group', offset='exposure')
        model_b.fit(data, 'claim_count ~ vehicle_type', offset='exposure')

        table = double_lift_chart(model_a, model_b, data, actual_col='claim_count', n_deciles=5)

        assert 'decile' in table.columns
        assert table.shape[0] <= 5

    def test_minimum_bias_check(self, sample_frequency_data):
        data = sample_frequency_data.copy()
        model = FrequencyGLM(family='poisson', link='log')
        model.fit(data, 'claim_count ~ age_group', offset='exposure')

        bias = minimum_bias_check(model, data, actual_col='claim_count', factor_cols=['age_group'])

        assert 'age_group' in bias
        assert 'bias' in bias['age_group'].columns

    def test_claim_count_distribution(self, sample_frequency_data):
        data = sample_frequency_data.copy()
        model = FrequencyGLM(family='poisson', link='log')
        model.fit(data, 'claim_count ~ age_group', offset='exposure')

        dist = claim_count_distribution(model, data, count_col='claim_count')

        assert 'distribution' in dist
        assert 'summary' in dist
        assert dist['summary']['n_obs'] == len(data)

    def test_loss_ratio_validation(self, sample_frequency_data):
        data = sample_frequency_data.copy()
        data['premium'] = data['exposure'] * 1000
        data['actual_loss'] = data['claim_count'] * 500

        model = FrequencyGLM(family='poisson', link='log')
        model.fit(data, 'claim_count ~ age_group', offset='exposure')

        lr = loss_ratio_validation(model, data, premium_col='premium', actual_loss_col='actual_loss', target_lr=0.6)

        assert 'summary' in lr
        assert 'detail' in lr
        assert 'observed_lr' in lr['summary']

    def test_coefficient_stability(self, sample_frequency_data):
        data = sample_frequency_data.copy()
        data['date'] = pd.date_range('2020-01-01', periods=len(data), freq='D')

        model = FrequencyGLM(family='poisson', link='log')
        model.fit(data, 'claim_count ~ age_group', offset='exposure')

        stability = coefficient_stability(model, data, date_col='date', n_splits=3)

        assert 'coefficient_splits' in stability
        assert 'stability' in stability


class TestActuarialDiagnosticsClass:
    def test_report_and_run_all(self, sample_frequency_data):
        data = sample_frequency_data.copy()
        data['premium'] = data['exposure'] * 1000
        data['actual_loss'] = data['claim_count'] * 500
        data['date'] = pd.date_range('2020-01-01', periods=len(data), freq='D')

        model = FrequencyGLM(family='poisson', link='log')
        model.fit(data, 'claim_count ~ age_group', offset='exposure')

        diag = ActuarialDiagnostics(
            model=model,
            data=data,
            actual_col='claim_count',
            segment_cols='age_group',
            exposure_col='exposure',
            premium_col='premium',
            target_lr=0.6
        )

        results = diag.run_all()
        report = diag.report()

        assert isinstance(results, dict)
        assert isinstance(report, str)
        assert 'Actuarial Diagnostics Report' in report
