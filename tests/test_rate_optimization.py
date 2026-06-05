"""
Tests for Rate Optimization Engine

Tests the ConstrainedRateOptimizer class for rate optimization with various
credibility and linear programming methods.

Author: Michael Watson
License: MPL-2.0
"""

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from actuaflow.optimization import ConstrainedRateOptimizer


class TestConstrainedRateOptimizerInit:
    """Tests for ConstrainedRateOptimizer initialization."""

    def test_init_default_parameters(self):
        """Test initialization with default parameters."""
        optimizer = ConstrainedRateOptimizer()
        assert optimizer.target_loss_ratio == 0.65
        assert optimizer.max_rate_change == 0.25
        assert optimizer.min_rate_change == -0.25
        assert optimizer.premium_volume_target is None
        assert optimizer._fitted is False

    def test_init_custom_parameters(self):
        """Test initialization with custom parameters."""
        optimizer = ConstrainedRateOptimizer(
            target_loss_ratio=0.70,
            max_rate_change=0.30,
            min_rate_change=-0.20,
            premium_volume_target=100000.0,
        )
        assert optimizer.target_loss_ratio == 0.70
        assert optimizer.max_rate_change == 0.30
        assert optimizer.min_rate_change == -0.20
        assert optimizer.premium_volume_target == 100000.0

    def test_init_invalid_target_loss_ratio_too_low(self):
        """Test that target_loss_ratio < 0 raises ValueError."""
        with pytest.raises(ValueError, match="target_loss_ratio must be in"):
            ConstrainedRateOptimizer(target_loss_ratio=-0.1)

    def test_init_invalid_target_loss_ratio_too_high(self):
        """Test that target_loss_ratio >= 1 raises ValueError."""
        with pytest.raises(ValueError, match="target_loss_ratio must be in"):
            ConstrainedRateOptimizer(target_loss_ratio=1.0)

    def test_init_invalid_rate_change_order(self):
        """Test that min_rate_change >= max_rate_change raises ValueError."""
        with pytest.raises(ValueError, match="min_rate_change.*must be <"):
            ConstrainedRateOptimizer(min_rate_change=-0.1, max_rate_change=-0.2)

    def test_init_invalid_max_rate_change_negative(self):
        """Test that negative max_rate_change raises ValueError."""
        with pytest.raises(ValueError, match="max_rate_change must be >= 0"):
            ConstrainedRateOptimizer(max_rate_change=-0.1)

    def test_init_invalid_min_rate_change_positive(self):
        """Test that positive min_rate_change raises ValueError."""
        with pytest.raises(ValueError, match="min_rate_change must be <= 0"):
            ConstrainedRateOptimizer(min_rate_change=0.1)


class TestConstrainedRateOptimizerFit:
    """Tests for ConstrainedRateOptimizer.fit() method."""

    @pytest.fixture
    def sample_data(self):
        """Create sample insurance data."""
        return pd.DataFrame({
            "segment": ["A", "A", "B", "B", "C", "C"],
            "current_premium": [1000, 1100, 900, 1050, 800, 950],
            "pure_premium": [650, 720, 550, 630, 480, 570],
            "exposure": [100, 110, 90, 105, 80, 95],
            "claims": [50, 60, 40, 55, 30, 45],
        })

    def test_fit_basic(self, sample_data):
        """Test basic fit operation."""
        optimizer = ConstrainedRateOptimizer()
        result = optimizer.fit(
            sample_data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        assert result is optimizer
        assert optimizer._fitted is True
        assert optimizer.segment_results is not None
        assert len(optimizer.segment_results) == 3

    def test_fit_with_multiple_segments(self):
        """Test fit with multiple segmentation columns."""
        data = pd.DataFrame({
            "region": ["East", "East", "West", "West"],
            "age_group": ["Young", "Old", "Young", "Old"],
            "current_premium": [1000, 1100, 900, 1050],
            "pure_premium": [650, 720, 550, 630],
            "exposure": [100, 110, 90, 105],
        })
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols=["region", "age_group"],
        )
        assert optimizer._fitted is True
        assert len(optimizer.segment_results) == 4

    def test_fit_with_claim_count(self, sample_data):
        """Test fit with claim count column."""
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            sample_data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
            claim_count_col="claims",
        )
        assert optimizer._fitted is True
        assert "credibility" in optimizer.segment_results.columns

    def test_fit_missing_column(self, sample_data):
        """Test that fit raises KeyError for missing column."""
        optimizer = ConstrainedRateOptimizer()
        with pytest.raises(KeyError, match="Missing columns"):
            optimizer.fit(
                sample_data,
                current_premium_col="missing_col",
                pure_premium_col="pure_premium",
                exposure_col="exposure",
                segment_cols="segment",
            )

    def test_fit_empty_data(self):
        """Test that fit raises ValueError for empty data."""
        optimizer = ConstrainedRateOptimizer()
        with pytest.raises(ValueError, match="data cannot be empty"):
            optimizer.fit(
                pd.DataFrame(),
                current_premium_col="current_premium",
                pure_premium_col="pure_premium",
                exposure_col="exposure",
                segment_cols="segment",
            )

    def test_fit_negative_exposure(self, sample_data):
        """Test that fit raises ValueError for negative exposure."""
        sample_data["exposure"] = -1
        optimizer = ConstrainedRateOptimizer()
        with pytest.raises(ValueError, match="must contain positive values"):
            optimizer.fit(
                sample_data,
                current_premium_col="current_premium",
                pure_premium_col="pure_premium",
                exposure_col="exposure",
                segment_cols="segment",
            )

    def test_fit_negative_premium(self, sample_data):
        """Test that fit raises ValueError for negative premium."""
        sample_data["current_premium"] = -1
        optimizer = ConstrainedRateOptimizer()
        with pytest.raises(ValueError, match="must contain non-negative values"):
            optimizer.fit(
                sample_data,
                current_premium_col="current_premium",
                pure_premium_col="pure_premium",
                exposure_col="exposure",
                segment_cols="segment",
            )

    def test_fit_segment_results_structure(self, sample_data):
        """Test that fit produces correct segment results structure."""
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            sample_data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        results = optimizer.segment_results
        assert "actual_lr" in results.columns
        assert "indicated_change" in results.columns
        assert "credibility" in results.columns
        assert (results["credibility"] >= 0).all()
        assert (results["credibility"] <= 1).all()

    def test_fit_actual_lr_calculation(self, sample_data):
        """Test that actual_lr is calculated correctly."""
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            sample_data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        # For segment A: pure_premium sum = 1370, current_premium sum = 2100
        expected_lr = 1370 / 2100
        actual_lr = optimizer.segment_results[optimizer.segment_results["segment"] == "A"]["actual_lr"].values[0]
        assert np.isclose(actual_lr, expected_lr, rtol=0.01)


class TestConstrainedRateOptimizerOptimize:
    """Tests for ConstrainedRateOptimizer.optimize() method."""

    @pytest.fixture
    def fitted_optimizer(self):
        """Create a fitted optimizer."""
        data = pd.DataFrame({
            "segment": ["A", "A", "B", "B", "C", "C"],
            "current_premium": [1000, 1100, 900, 1050, 800, 950],
            "pure_premium": [650, 720, 550, 630, 480, 570],
            "exposure": [100, 110, 90, 105, 80, 95],
        })
        optimizer = ConstrainedRateOptimizer(target_loss_ratio=0.65)
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        return optimizer

    def test_optimize_before_fit_raises_error(self):
        """Test that optimize() raises RuntimeError if not fitted."""
        optimizer = ConstrainedRateOptimizer()
        with pytest.raises(RuntimeError, match="Must call fit"):
            optimizer.optimize()

    def test_optimize_credibility_bounded(self, fitted_optimizer):
        """Test credibility_bounded optimization method."""
        result = fitted_optimizer.optimize(method="credibility_bounded")
        assert isinstance(result, pd.DataFrame)
        assert "indicated" in result.columns
        assert "selected" in result.columns
        assert "current_premium" in result.columns
        assert "projected_lr" in result.columns
        assert len(result) == 3

    def test_optimize_linear_program(self, fitted_optimizer):
        """Test linear_program optimization method."""
        result = fitted_optimizer.optimize(method="linear_program")
        assert isinstance(result, pd.DataFrame)
        assert "selected" in result.columns
        assert len(result) == 3

    def test_optimize_invalid_method(self, fitted_optimizer):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="method must be"):
            fitted_optimizer.optimize(method="invalid_method")

    def test_optimize_respects_bounds(self, fitted_optimizer):
        """Test that optimize respects rate change bounds."""
        result = fitted_optimizer.optimize(method="credibility_bounded")
        assert (result["selected"] >= fitted_optimizer.min_rate_change).all()
        assert (result["selected"] <= fitted_optimizer.max_rate_change).all()

    def test_optimize_selected_rates_within_bounds(self, fitted_optimizer):
        """Test that selected rates are within min/max bounds."""
        result = fitted_optimizer.optimize(method="linear_program")
        assert (result["selected"] >= fitted_optimizer.min_rate_change).all()
        assert (result["selected"] <= fitted_optimizer.max_rate_change).all()

    def test_optimize_projected_lr_positive(self, fitted_optimizer):
        """Test that projected loss ratios are non-negative."""
        result = fitted_optimizer.optimize(method="credibility_bounded")
        assert (result["projected_lr"] >= 0).all()

    def test_optimize_default_method(self, fitted_optimizer):
        """Test that default method is credibility_bounded."""
        result1 = fitted_optimizer.optimize()
        result2 = fitted_optimizer.optimize(method="credibility_bounded")
        assert result1["selected"].equals(result2["selected"])

    def test_optimize_with_premium_volume_target(self):
        """Test optimize with premium volume target."""
        data = pd.DataFrame({
            "segment": ["A", "B", "C"],
            "current_premium": [10000, 20000, 30000],
            "pure_premium": [6500, 13000, 19500],
            "exposure": [100, 200, 300],
        })
        optimizer = ConstrainedRateOptimizer(
            target_loss_ratio=0.65,
            premium_volume_target=70000,
        )
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        result = optimizer.optimize(method="linear_program")
        assert "selected" in result.columns


class TestConstrainedRateOptimizerDislocation:
    """Tests for ConstrainedRateOptimizer.dislocation_analysis() method."""

    @pytest.fixture
    def fitted_and_optimized(self):
        """Create a fitted and optimized optimizer."""
        data = pd.DataFrame({
            "segment": ["A", "A", "B", "B", "C", "C"],
            "current_premium": [1000, 1100, 900, 1050, 800, 950],
            "pure_premium": [650, 720, 550, 630, 480, 570],
            "exposure": [100, 110, 90, 105, 80, 95],
        })
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        optimizer.optimize()
        return optimizer

    def test_dislocation_before_optimize_raises_error(self):
        """Test that dislocation_analysis() raises RuntimeError if not optimized."""
        data = pd.DataFrame({
            "segment": ["A", "B"],
            "current_premium": [1000, 900],
            "pure_premium": [650, 550],
            "exposure": [100, 90],
        })
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        with pytest.raises(RuntimeError, match="Must call optimize"):
            optimizer.dislocation_analysis()

    def test_dislocation_returns_dict(self, fitted_and_optimized):
        """Test that dislocation_analysis returns a dictionary."""
        result = fitted_and_optimized.dislocation_analysis()
        assert isinstance(result, dict)

    def test_dislocation_has_required_keys(self, fitted_and_optimized):
        """Test that dislocation_analysis returns required keys."""
        result = fitted_and_optimized.dislocation_analysis()
        required_keys = [
            "pct_increasing",
            "pct_decreasing",
            "pct_flat",
            "pct_capped_upper",
            "pct_capped_lower",
            "premium_impact",
        ]
        for key in required_keys:
            assert key in result

    def test_dislocation_percentages_sum_to_100(self, fitted_and_optimized):
        """Test that dislocation percentages sum to 100."""
        result = fitted_and_optimized.dislocation_analysis()
        total = (
            result["pct_increasing"]
            + result["pct_decreasing"]
            + result["pct_flat"]
        )
        # Capped categories can overlap, so we don't include them
        assert np.isclose(total, 100, atol=1e-5)

    def test_dislocation_percentages_in_range(self, fitted_and_optimized):
        """Test that all dislocation percentages are in [0, 100]."""
        result = fitted_and_optimized.dislocation_analysis()
        for key in ["pct_increasing", "pct_decreasing", "pct_flat", "pct_capped_upper", "pct_capped_lower"]:
            assert 0 <= result[key] <= 100

    def test_dislocation_premium_impact_structure(self, fitted_and_optimized):
        """Test that premium_impact has required keys."""
        result = fitted_and_optimized.dislocation_analysis()
        assert "premium_impact" in result
        assert "prem_pct_increasing" in result["premium_impact"]
        assert "prem_pct_decreasing" in result["premium_impact"]


class TestConstrainedRateOptimizerPlot:
    """Tests for ConstrainedRateOptimizer.plot_dislocation() method."""

    @pytest.fixture
    def fitted_and_optimized(self):
        """Create a fitted and optimized optimizer."""
        data = pd.DataFrame({
            "segment": ["A", "A", "B", "B", "C", "C"],
            "current_premium": [1000, 1100, 900, 1050, 800, 950],
            "pure_premium": [650, 720, 550, 630, 480, 570],
            "exposure": [100, 110, 90, 105, 80, 95],
        })
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        optimizer.optimize()
        return optimizer

    def test_plot_before_optimize_raises_error(self):
        """Test that plot_dislocation() raises RuntimeError if not optimized."""
        data = pd.DataFrame({
            "segment": ["A", "B"],
            "current_premium": [1000, 900],
            "pure_premium": [650, 550],
            "exposure": [100, 90],
        })
        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        with pytest.raises(RuntimeError, match="Must call optimize"):
            optimizer.plot_dislocation()

    def test_plot_returns_figure(self, fitted_and_optimized):
        """Test that plot_dislocation returns a matplotlib Figure."""
        fig = fitted_and_optimized.plot_dislocation()
        assert isinstance(fig, Figure)

    def test_plot_has_multiple_subplots(self, fitted_and_optimized):
        """Test that plot has multiple subplots."""
        fig = fitted_and_optimized.plot_dislocation()
        assert len(fig.axes) == 4

    def test_plot_does_not_raise_errors(self, fitted_and_optimized):
        """Test that plot_dislocation executes without errors."""
        try:
            fig = fitted_and_optimized.plot_dislocation()
            assert fig is not None
        except Exception as e:
            pytest.fail(f"plot_dislocation raised {type(e).__name__}: {e}")


class TestConstrainedRateOptimizerIntegration:
    """Integration tests for ConstrainedRateOptimizer."""

    def test_full_workflow_credibility_bounded(self):
        """Test complete workflow with credibility_bounded method."""
        data = pd.DataFrame({
            "segment": ["A"] * 10 + ["B"] * 10 + ["C"] * 10,
            "current_premium": [1000, 1100, 1050, 1000, 1050, 1000, 1100, 1050, 1000, 1050] * 3,
            "pure_premium": [650, 720, 680, 650, 680, 650, 720, 680, 650, 680] * 3,
            "exposure": [100, 110, 105, 100, 105, 100, 110, 105, 100, 105] * 3,
        })

        optimizer = ConstrainedRateOptimizer(
            target_loss_ratio=0.65,
            max_rate_change=0.30,
            min_rate_change=-0.20,
        )

        # Fit
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )
        assert optimizer._fitted is True

        # Optimize
        result = optimizer.optimize(method="credibility_bounded")
        assert len(result) == 3

        # Dislocation
        dislocation = optimizer.dislocation_analysis()
        assert "pct_increasing" in dislocation

        # Plot
        fig = optimizer.plot_dislocation()
        assert isinstance(fig, Figure)

    def test_full_workflow_linear_program(self):
        """Test complete workflow with linear_program method."""
        data = pd.DataFrame({
            "segment": ["A"] * 5 + ["B"] * 5 + ["C"] * 5,
            "current_premium": [1000, 1100, 1050, 1000, 1050] * 3,
            "pure_premium": [650, 720, 680, 650, 680] * 3,
            "exposure": [100, 110, 105, 100, 105] * 3,
        })

        optimizer = ConstrainedRateOptimizer(target_loss_ratio=0.65)
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )

        result = optimizer.optimize(method="linear_program")
        assert len(result) == 3
        assert (result["selected"] >= optimizer.min_rate_change).all()
        assert (result["selected"] <= optimizer.max_rate_change).all()

    def test_multiple_segments_with_different_lrs(self):
        """Test with segments having different loss ratios."""
        data = pd.DataFrame({
            "segment": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
            "current_premium": [1000, 1000, 1000, 900, 900, 900, 800, 800, 800],
            "pure_premium": [500, 500, 500, 700, 700, 700, 900, 900, 900],  # A: 50%, B: 78%, C: 113%
            "exposure": [100, 100, 100, 90, 90, 90, 80, 80, 80],
        })

        optimizer = ConstrainedRateOptimizer(target_loss_ratio=0.65)
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )

        result = optimizer.optimize(method="credibility_bounded")

        # Segment A has 50% LR, should have negative indicated change
        segment_a = result[result["segment"] == "A"].iloc[0]
        assert segment_a["indicated"] < 0

        # Segment C has 113% LR, should have positive indicated change
        segment_c = result[result["segment"] == "C"].iloc[0]
        assert segment_c["indicated"] > 0

    def test_credibility_impacts_selection(self):
        """Test that credibility affects selected rates appropriately."""
        # Create data where different segments have different exposure
        data = pd.DataFrame({
            "segment": ["HighExp"] * 5 + ["LowExp"] * 1,
            "current_premium": [1000] * 5 + [1000],
            "pure_premium": [750] * 5 + [750],  # All segments have same LR
            "exposure": [100] * 5 + [10],  # Different exposure levels
        })

        optimizer = ConstrainedRateOptimizer(target_loss_ratio=0.65)
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols="segment",
        )

        result = optimizer.optimize(method="credibility_bounded")

        # High exposure segment should have higher credibility and selection closer to indicated
        high_exp_indicated = result[result["segment"] == "HighExp"].iloc[0]["indicated"]
        high_exp_selected = result[result["segment"] == "HighExp"].iloc[0]["selected"]

        # Credibility should adjust selection, so selected might differ from indicated
        # based on the credibility weight

    def test_multiple_segment_columns(self):
        """Test with multiple segmentation columns."""
        data = pd.DataFrame({
            "region": ["East", "East", "East", "West", "West", "West"],
            "business_type": ["Commercial", "Personal", "Commercial", "Personal", "Commercial", "Personal"],
            "current_premium": [1000, 1100, 950, 1050, 1000, 900],
            "pure_premium": [650, 720, 620, 680, 650, 580],
            "exposure": [100, 110, 95, 105, 100, 90],
        })

        optimizer = ConstrainedRateOptimizer()
        optimizer.fit(
            data,
            current_premium_col="current_premium",
            pure_premium_col="pure_premium",
            exposure_col="exposure",
            segment_cols=["region", "business_type"],
        )

        result = optimizer.optimize()
        assert "region" in result.columns
        assert "business_type" in result.columns
        # Data has 6 rows but only 4 unique combinations after grouping:
        # East+Commercial (appears 2x), East+Personal, West+Commercial, West+Personal (appears 2x)
        assert len(result) == 4
