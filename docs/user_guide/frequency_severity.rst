Frequency and Severity Modeling
================================

This page describes how to fit frequency and severity models in ActuaFlow and combine them.

Frequency model:

- Use `FrequencyModel` to model claim count per policy.
- Call `prepare_data()` to merge claim counts with policy records.
- Call `fit(formula, offset='exposure')` and inspect `diagnostics_`.

Severity model:

- Use `SeverityModel` to model positive claim amounts.
- Call `prepare_data()` to filter non-positive claims and attach policy factors.
- Call `fit(formula)` and inspect `diagnostics_`.

Combine models:

- Use `combine_models(freq_model, sev_model)` to create `AggregateModel`.
- Use `predict_pure_premium(data, exposure='exposure')`.
- Use `create_factor_table()` for frequency-severity relativities.
- Use `FrequencySeverityCopula` to assess dependence, simulate joint frequency-severity outcomes, and estimate aggregate loss under correlation.

Detailed method reference
-------------------------

FrequencyModel
~~~~~~~~~~~~~~

- `prepare_data(policy_data, claims_data, policy_id='policy_id', ...)`: join claims counts to policy records, fill zeros, optional custom IDs.
- `fit(formula, data=None, offset=None, weights=None)`: fit Poisson/Negative Binomial GLM.
- `predict(newdata=None)`: get expected claim count.
- `summary()`: returns dataframe with coefficients, standard errors, p-values, relativities.
- `get_relativities()`: factor relativities for log link.
- `check_fit()`: AIC/BIC/dispersion warnings and influential points.
- `variable_selection(candidate_vars, criterion='aic', direction='both', ...)`: stepwise model selection.

SeverityModel
~~~~~~~~~~~~~

- `prepare_data(claims_data, policy_data=None, policy_id='policy_id', ...)`: keeps positive claims, optionally caps large losses.
- `fit(formula, data=None, weights=None)`: fit Gamma/Inverse Gaussian/Lognormal through `SeverityGLM`.
- `predict(newdata=None)`: returns expected claim severity on response scale.
- `fit_large_loss_handler(amount_col='amount', threshold=None, percentile=None)`: fit large-loss quantile handler.
- `analyze_residuals()`: resid std, skewness, kurtosis and QQ data.

FrequencySeverityCopula
~~~~~~~~~~~~~~~~~~~~~~~

- `fit(data, freq_col, sev_col, weight_col=None)`: estimate dependence using Spearman rank correlation and compute tail dependence.
- `simulate(n_sim=10000, random_state=None)`: simulate joint frequency and severity outcomes under the copula.
- `dependence_summary()`: return Spearman rho, tail dependence, p-value, and alert guidance.
- `expected_aggregate(n_policies=1, n_sim=10000, random_state=None)`: compute expected aggregate loss per policy and total exposure.

AggregateModel
~~~~~~~~~~~~~~

- `create_factor_table()`: multiplies frequency/severity relativities; useful for tariff tables.
- `predict_pure_premium(data, exposure=None)`: frequency*severity optionally scaled by exposure.

Scientific references
~~~~~~~~~~~~~~~~~~~~~

- Poisson / Negative Binomial GLM: McCullagh, P. & Nelder, J.A. (1989), "Generalized Linear Models".
- Gamma / Inverse Gaussian severity: Jørgensen, B. (1997), "The Theory of Dispersion Models".
- Tweedie pure premium: Dunn, P.K. & Smyth, G.K. (2005), "Series Evaluation of Tweedie Exponential Dispersion Model Densities".

Quick implementation guide
~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Prepare policy/claims with `FrequencyModel.prepare_data`.
2. Fit frequency with `fit` + `offset='exposure'`.
3. Prepare severity with `SeverityModel.prepare_data` and apply `fit` to positive claims.
4. Combine with `aggregate_model = combine_models(freq_model, sev_model)`.
5. Get pure premium with `aggregate_model.predict_pure_premium(newdata, exposure='exposure')`.
6. Inspect diagnostics with `freq_model.diagnostics_`, `sev_model.diagnostics_`.

Note: This reference corresponds to ActuaFlow v0.3.0 and reflects actual method behavior in code; any future versions may introduce additional methods.
