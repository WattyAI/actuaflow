# GLM Guide

This guide explains the GLM concepts used in ActuaFlow and recommended workflows:

- Frequency vs Severity modeling
- Choosing distribution families (Poisson, NB, Gamma, Tweedie)
- Link functions and offsets
- Model diagnostics and validation

Add examples and code snippets to illustrate typical workflows.

## Advanced GLM Variants

Beyond the core `FrequencyGLM`/`SeverityGLM`/`TweedieGLM` wrappers, `actuaflow.glm` provides:

- **`GAM`**: smooth non-linear predictor effects.
- **`MonotoneGLM`**: fits an unconstrained GLM then applies isotonic-regression monotonicity constraints (`monotone_increasing`/`monotone_decreasing`) to ordered categorical predictors.
- **`QuantileGLM`**: conditional quantile regression (statsmodels `QuantReg`) with `predict_at_quantiles()` and severity fan plots via `plot_quantile_fan()`.
- **`BayesianGLM`**: PyMC-based Bayesian Poisson/Gamma GLM with `credible_intervals()` and `compare_to_frequentist()`. Requires the optional `pymc` dependency.
- **`HierarchicalGLM`**: mixed-effects/hierarchical GLM via statsmodels `MixedLM` for Gaussian responses, with optional pymer4/rpy2 support for Poisson/Gamma families; exposes `random_effects_summary()` and `icc()`.

## Quantile Premium Principle (QPP)

`actuaflow.glm.qpp` prices a policy at the quantile of its severity distribution implied by the frequency model's zero-claim probability, rather than at the expected loss:

- `FrequencyModel.predict_zero_probability()`: policy-specific zero-claim probability.
- `QPPAdjuster.predict_adjusted_severity()`: severity at a per-policy quantile.
- `QPPPricer.predict_premium()` / `predict_pure_premium()`: combines both into a QPP premium.

Note: `actuaflow.glm.qpp.FrequencyModel` is a lightweight wrapper used only by the QPP workflow — it is a different class from the top-level `actuaflow.FrequencyModel` used in the standard frequency-severity workflow.
