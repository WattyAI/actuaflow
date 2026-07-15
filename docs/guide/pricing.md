# Pricing Guide

This guide covers the actuarial pricing workflow supported by ActuaFlow:

- Data preparation: policies and claims aggregation
- Frequency-severity modeling and combining models
- Creating rating tables and applying relativities
- Premium loading and impact analysis

Include short runnable examples and links to the API reference.

## Tariff Plans & Rating Engine

`actuaflow.tariff` builds production rating tables from a fitted GLM:

- `build_tariff_from_glm()` constructs a `TariffPlan` directly from a fitted model's `coefficients_`.
- `TariffPlan` holds a base rate, `FactorTable` relativities, tier adjustments, and eligibility rules; supports `rate()`/`rate_with_trace()`, JSON/YAML export via `to_json()`/`to_yaml()`/`export_json()`/`export_yaml()`, and `compare_versions()` for diffing tariff versions.
- `RatingEngine` is a thin wrapper around a `TariffPlan` for scoring datasets.

## Rate Optimization

`ConstrainedRateOptimizer` (`actuaflow.optimization`) optimizes segment-level rate changes subject to a target loss ratio and min/max rate-change bounds, using credibility-bounded and linear-programming methods. After `fit()`/`optimize()`, `dislocation_analysis()` and `plot_dislocation()` summarize the resulting premium dislocation by segment.

## Regulatory Compliance & Filing

`actuaflow.compliance` supports rate filing workflows for regulated markets (e.g. AR, CA, GR):

- `RateIndicationSummary`: actual loss ratios, indicated rates, credibility weights, and selection flags.
- `RateFilingPackage`: bundles rate indications and dislocation analyses, and runs `anti_discrimination_check()` on protected-class attributes.
- `SERFFExporter`: exports rating relativities to SERFF-compliant XML (`export_xml()`) or flat CSV (`export_csv()`).

## Data Quality

Before fitting, `DataQualityChecker` (`actuaflow.data`) provides `missing_value_report()`, `outlier_report()`, `winsorise()`, `factor_consolidation()`, `auto_bin_continuous()`, `leakage_check()`, and `calibration_curve()`. `AutoImputer` provides basic missing-value imputation via `fit_transform()`.
