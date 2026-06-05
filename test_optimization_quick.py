#!/usr/bin/env python
"""Quick test of ConstrainedRateOptimizer functionality"""

import pandas as pd
from actuaflow import ConstrainedRateOptimizer

# Create sample data
data = pd.DataFrame({
    "segment": ["A", "A", "B", "B", "C", "C"],
    "current_premium": [1000, 1100, 900, 1050, 800, 950],
    "pure_premium": [650, 720, 550, 630, 480, 570],
    "exposure": [100, 110, 90, 105, 80, 95],
})

# Test workflow
optimizer = ConstrainedRateOptimizer(target_loss_ratio=0.65)
optimizer.fit(
    data,
    current_premium_col="current_premium",
    pure_premium_col="pure_premium",
    exposure_col="exposure",
    segment_cols="segment",
)

# Optimize
result = optimizer.optimize(method="credibility_bounded")
print("✓ Optimization completed successfully")
print(f"✓ Result shape: {result.shape}")
print(f"✓ Columns: {list(result.columns)}")

# Dislocation analysis
dislocation = optimizer.dislocation_analysis()
print(f"✓ Dislocation analysis completed: {list(dislocation.keys())}")

# Plot
fig = optimizer.plot_dislocation()
print(f"✓ Plot created successfully: {type(fig).__name__}")

print("\n✓ All functionality verified!")
