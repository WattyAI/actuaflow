import numpy as np
import pandas as pd


class BuhlmannCredibility:
    def __init__(self):
        self._fitted = False
        self.K = None
        self.EPV = None
        self.VHM = None
        self.grand_mean = None
        self.summary_table = None

    def fit(self, data: pd.DataFrame, group_col: str, exposure_col: str, loss_col: str):
        if group_col not in data.columns or exposure_col not in data.columns or loss_col not in data.columns:
            raise KeyError("group_col, exposure_col and loss_col must exist in data")

        d = data[[group_col, exposure_col, loss_col]].dropna().copy()
        if d.empty:
            raise ValueError("No data to fit")

        # per-group aggregations
        agg = d.groupby(group_col).apply(
            lambda g: pd.Series({
                'total_exposure': g[exposure_col].sum(),
                'weighted_mean': (g[loss_col] * g[exposure_col]).sum() / g[exposure_col].sum() if g[exposure_col].sum() > 0 else 0.0,
                'within_var': np.average((g[loss_col] - (g[loss_col] * g[exposure_col]).sum() / g[exposure_col].sum()) ** 2, weights=g[exposure_col]) if len(g) > 1 and g[exposure_col].sum() > 0 else 0.0
            })
        )

        agg['exp_wt'] = agg['total_exposure']
        total_exposure = agg['total_exposure'].sum()
        if total_exposure == 0:
            raise ValueError("Total exposure must be > 0")

        overall_mean = (agg['weighted_mean'] * agg['total_exposure']).sum() / total_exposure

        # EPV: weighted average of within-group variance
        EPV = (agg['within_var'] * agg['total_exposure']).sum() / total_exposure

        # between-group variance
        group_means = agg['weighted_mean']
        between_var = np.average((group_means - overall_mean) ** 2, weights=agg['total_exposure'])

        mean_exposure = agg['total_exposure'].mean()
        if mean_exposure <= 0:
            raise ValueError("Mean exposure must be > 0")

        VHM = max(0.0, between_var - EPV / mean_exposure)

        K = np.inf if VHM <= 0 else (EPV / VHM if VHM > 0 else np.inf)

        self.K = float(K) if np.isfinite(K) else np.inf
        self.EPV = float(EPV)
        self.VHM = float(VHM)
        self.grand_mean = float(overall_mean)

        table = agg.reset_index()[[group_col, 'total_exposure', 'weighted_mean']].rename(columns={
            'total_exposure': 'exposure',
            'weighted_mean': 'group_mean'
        })
        table['credibility'] = table['exposure'] / (table['exposure'] + self.K) if np.isfinite(self.K) else 0.0
        table['blended_rate'] = table['credibility'] * table['group_mean'] + (1 - table['credibility']) * self.grand_mean

        self.summary_table = pd.DataFrame({
            'K': [self.K],
            'EPV': [self.EPV],
            'VHM': [self.VHM],
            'grand_mean': [self.grand_mean],
            'mean_exposure': [mean_exposure],
        })

        self.summary_table = pd.concat([self.summary_table, pd.DataFrame({'group': table[group_col],
                                                                           'exposure': table['exposure'],
                                                                           'group_mean': table['group_mean'],
                                                                           'credibility': table['credibility'],
                                                                           'blended': table['blended_rate']})], axis=1)

        self._fitted = True
        return self

    def credibility(self, exposure: float or pd.Series) -> pd.Series:
        if not self._fitted:
            raise RuntimeError("Model must be fitted first")

        if self.K is None or not np.isfinite(self.K):
            return pd.Series(0.0, index=exposure.index) if isinstance(exposure, pd.Series) else 0.0

        if isinstance(exposure, pd.Series):
            z = exposure / (exposure + self.K)
            return z.clip(lower=0.0, upper=1.0)

        val = float(exposure) / (float(exposure) + self.K)
        return float(np.clip(val, 0.0, 1.0))

    def blend(self, experience_rate, exposure, manual_rate=None):
        z = self.credibility(exposure)
        if manual_rate is None:
            base = self.grand_mean
        else:
            base = float(manual_rate)

        if isinstance(experience_rate, pd.Series) or isinstance(z, pd.Series):
            return z * experience_rate + (1 - z) * base

        return float(z) * float(experience_rate) + (1 - float(z)) * base

    def summary(self) -> pd.DataFrame:
        if not self._fitted or self.summary_table is None:
            raise RuntimeError("Model must be fitted first")
        return self.summary_table
