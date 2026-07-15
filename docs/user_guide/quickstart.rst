Quickstart
==========

This page walks through a minimal working example using the core ActuaFlow modeling classes. Each section is one action for building frequency-severity pricing models.

1. Create synthetic policy and claim data.
2. Fit a frequency model with exposure and obtain diagnostics.
3. Fit a severity model on positive claim amounts.
4. Combine frequency and severity models to compute pure premium.

.. code-block:: python

    import pandas as pd
    from actuaflow import FrequencyModel, SeverityModel, FrequencySeverityCopula, combine_models

    policy = pd.DataFrame({
        'policy_id': [1, 2, 3, 4, 5],
        'age_group': ['young', 'young', 'mid', 'mid', 'old'],
        'exposure': [1.0, 0.8, 1.0, 1.0, 0.6]
    })
    claims = pd.DataFrame({
        'policy_id': [1, 1, 2, 4],
        'amount': [1000, 500, 1500, 2000]
    })

    freq = FrequencyModel()
    freq.prepare_data(policy, claims, policy_id='policy_id')
    freq.fit('claim_count ~ age_group', offset='exposure')

    sev = SeverityModel()
    sev.prepare_data(claims, policy, policy_id='policy_id', amount_col='amount')
    sev.fit('amount ~ age_group')

    agg = combine_models(freq, sev)
    pure_premium = agg.predict_pure_premium(policy, exposure='exposure')

    copula_data = pd.DataFrame({
        'claim_count': [0, 1, 2, 1, 3],
        'severity': [0.0, 120.0, 180.0, 140.0, 230.0],
    })

    copula = FrequencySeverityCopula(copula_type='gaussian')
    copula.fit(copula_data, freq_col='claim_count', sev_col='severity')

    print('Pure premium:', pure_premium.tolist())
    print('Dependence summary:', copula.dependence_summary())
    print('Frequency AIC:', freq.diagnostics_['aic'])
