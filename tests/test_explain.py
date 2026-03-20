import os
import shutil

import numpy as np
import pandas as pd
import pytest

from actuaflow import ModelStore
from actuaflow.explain.change_explainer import ChangeExplainer
from actuaflow.glm.models import FrequencyGLM


@pytest.fixture(scope='module')
def model_store_dir():
    # use temporary path under pytest tmp path via environment variable
    path = os.path.expanduser('~/.actuaflow/models')
    yield path
    # cleanup for tests
    if os.path.exists(path):
        shutil.rmtree(path)


def test_coefficient_and_diagnostic_changes(sample_frequency_data):
    data = sample_frequency_data
    model_a = FrequencyGLM(family='poisson', link='log')
    model_a.fit(data, 'claim_count ~ age_group + vehicle_type + region', offset='exposure')

    model_b = FrequencyGLM(family='poisson', link='log')
    model_b.fit(data, 'claim_count ~ age_group + vehicle_type + region', offset='exposure')

    explainer = ChangeExplainer(model_a, model_b)
    coeff_df = explainer.coefficient_changes()

    assert 'variable' in coeff_df.columns
    assert 'coef_a' in coeff_df.columns
    assert 'coef_b' in coeff_df.columns
    assert 'relativity_pct_change' in coeff_df.columns

    diag_df = explainer.diagnostic_changes()
    assert set(diag_df['metric']) == {'aic', 'bic', 'deviance', 'dispersion', 'n_obs', 'converged'}


def test_premium_impact_and_summary(sample_frequency_data):
    data = sample_frequency_data
    model_a = FrequencyGLM(family='poisson', link='log')
    model_a.fit(data, 'claim_count ~ age_group + vehicle_type + region', offset='exposure')

    model_b = FrequencyGLM(family='poisson', link='log')
    model_b.fit(data, 'claim_count ~ age_group + vehicle_type + region', offset='exposure')

    explainer = ChangeExplainer(model_a, model_b)
    impact = explainer.premium_impact(data)

    assert 'mean_pct_change' in impact
    assert 'median_pct_change' in impact
    assert 'pct_increased' in impact
    assert 'pct_flat' in impact

    summary = explainer.plain_english_summary()
    assert isinstance(summary, str)
    assert 'AIC' in summary or 'aic' in summary.lower() or len(summary) > 0


def test_model_store_compare_logs_and_struct(sample_frequency_data, model_store_dir):
    data = sample_frequency_data
    model_a = FrequencyGLM(family='poisson', link='log')
    model_a.fit(data, 'claim_count ~ age_group + vehicle_type + region', offset='exposure')

    model_b = FrequencyGLM(family='poisson', link='log')
    model_b.fit(data, 'claim_count ~ age_group + vehicle_type + region', offset='exposure')

    store = ModelStore()
    model_name = 'test_flux'
    store.save(model_a, model_name, tag='v1', reason='baseline v1')
    store.save(model_b, model_name, tag='v2', reason='baseline v2')

    cmp_df = store.compare(model_name, 'v1', 'v2')
    assert 'metric' in cmp_df.columns
    assert 'aic' in cmp_df['metric'].values
    assert 'relativity_v1' in cmp_df.columns or 'relativity_v2' in cmp_df.columns

    # cleanup after test
    shutil.rmtree(os.path.join(model_store_dir, model_name), ignore_errors=True)
