import os
import pickle
import json
from pathlib import Path
from typing import Optional
import pandas as pd
from datetime import datetime

from actuaflow.glm.models import BaseGLM


class ModelStore:
    """
    Model registry for storing and versioning GLM models.

    Provides persistent storage with metadata tracking for model comparison
    and lifecycle management.
    """

    def __init__(self, base_path: Optional[str] = None):
        if base_path is None:
            base_path = os.path.expanduser("~/.actuaflow/models")
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def save(self, model: BaseGLM, name: str, tag: str = "latest", reason: str = "") -> str:
        """
        Save a model with metadata.

        Parameters
        ----------
        model : BaseGLM
            The fitted model to save
        name : str
            Model name (creates subdirectory)
        tag : str, default="latest"
            Version tag
        reason : str, default=""
            Reason for this version

        Returns
        -------
        str
            Path to the saved pickle file
        """
        model_dir = self.base_path / name
        model_dir.mkdir(exist_ok=True)

        # Save pickle
        pkl_path = model_dir / f"{tag}.pkl"
        with open(pkl_path, 'wb') as f:
            pickle.dump(model, f)

        # Create metadata
        metadata = {
            "name": name,
            "tag": tag,
            "reason": reason,
            "timestamp": datetime.now().isoformat(),
            "model_type": type(model).__name__,
            "family": getattr(model, 'family', None),
            "link": getattr(model, 'link', None),
            "aic": getattr(model, '_result', {}).get('aic', None) if hasattr(model, '_result') and model._result else None,
            "bic": getattr(model, '_result', {}).get('bic', None) if hasattr(model, '_result') and model._result else None,
            "n_obs": getattr(model, '_n_obs', None),
            "formula": getattr(model, '_formula', None),
            "params_keys": list(getattr(model, '_result', {}).get('params', {}).keys()) if hasattr(model, '_result') and model._result else []
        }

        # Save sidecar JSON
        json_path = model_dir / f"{tag}.json"
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        return str(pkl_path)

    def load(self, name: str, tag: str = "latest") -> BaseGLM:
        """
        Load a model from storage.

        Parameters
        ----------
        name : str
            Model name
        tag : str, default="latest"
            Version tag

        Returns
        -------
        BaseGLM
            The loaded model
        """
        pkl_path = self.base_path / name / f"{tag}.pkl"
        with open(pkl_path, 'rb') as f:
            return pickle.load(f)

    def list_versions(self, name: str) -> pd.DataFrame:
        """
        List all versions of a model.

        Parameters
        ----------
        name : str
            Model name

        Returns
        -------
        pd.DataFrame
            Versions sorted by timestamp descending
        """
        model_dir = self.base_path / name
        if not model_dir.exists():
            return pd.DataFrame(columns=['tag', 'timestamp', 'reason', 'aic', 'bic', 'n_obs'])

        versions = []
        for json_file in model_dir.glob("*.json"):
            with open(json_file, 'r') as f:
                metadata = json.load(f)
                versions.append({
                    'tag': metadata.get('tag'),
                    'timestamp': metadata.get('timestamp'),
                    'reason': metadata.get('reason'),
                    'aic': metadata.get('aic'),
                    'bic': metadata.get('bic'),
                    'n_obs': metadata.get('n_obs')
                })

        df = pd.DataFrame(versions)
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp', ascending=False)
        return df

    def compare(self, name: str, tag_a: str, tag_b: str) -> pd.DataFrame:
        """
        Compare two model versions.

        Parameters
        ----------
        name : str
            Model name
        tag_a, tag_b : str
            Version tags to compare

        Returns
        -------
        pd.DataFrame
            Comparison dataframe
        """
        model_a = self.load(name, tag_a)
        model_b = self.load(name, tag_b)

        # Side-by-side comparison
        comparison = pd.DataFrame({
            'metric': ['aic', 'bic', 'n_obs', 'family', 'link', 'formula'],
            f'{tag_a}': [
                getattr(model_a, '_result', {}).get('aic', None) if hasattr(model_a, '_result') and model_a._result else None,
                getattr(model_a, '_result', {}).get('bic', None) if hasattr(model_a, '_result') and model_a._result else None,
                getattr(model_a, '_n_obs', None),
                getattr(model_a, 'family', None),
                getattr(model_a, 'link', None),
                getattr(model_a, '_formula', None)
            ],
            f'{tag_b}': [
                getattr(model_b, '_result', {}).get('aic', None) if hasattr(model_b, '_result') and model_b._result else None,
                getattr(model_b, '_result', {}).get('bic', None) if hasattr(model_b, '_result') and model_b._result else None,
                getattr(model_b, '_n_obs', None),
                getattr(model_b, 'family', None),
                getattr(model_b, 'link', None),
                getattr(model_b, '_formula', None)
            ]
        })

        # Coefficient comparison
        if hasattr(model_a, '_result') and model_a._result and hasattr(model_b, '_result') and model_b._result:
            params_a = model_a._result.params
            params_b = model_b._result.params

            all_params = set(params_a.index).union(set(params_b.index))
            coef_comparison = []
            for param in all_params:
                coef_a = params_a.get(param, None)
                coef_b = params_b.get(param, None)
                abs_diff = (coef_a - coef_b) if coef_a is not None and coef_b is not None else None
                pct_diff = (abs_diff / coef_a * 100) if coef_a and abs_diff else None
                relativity_a = coef_a / params_a.iloc[0] if len(params_a) > 0 and coef_a else None
                relativity_b = coef_b / params_b.iloc[0] if len(params_b) > 0 and coef_b else None

                coef_comparison.append({
                    'param': param,
                    f'coef_{tag_a}': coef_a,
                    f'coef_{tag_b}': coef_b,
                    'abs_diff': abs_diff,
                    'pct_diff': pct_diff,
                    f'relativity_{tag_a}': relativity_a,
                    f'relativity_{tag_b}': relativity_b
                })

            coef_df = pd.DataFrame(coef_comparison)
            # Concatenate the two dataframes
            result = pd.concat([comparison, coef_df], ignore_index=True)
        else:
            result = comparison

        return result

    def compare_predictions(self, name: str, tag_a: str, tag_b: str, newdata: pd.DataFrame) -> pd.DataFrame:
        """
        Compare predictions from two model versions.

        Parameters
        ----------
        name : str
            Model name
        tag_a, tag_b : str
            Version tags
        newdata : pd.DataFrame
            Data for predictions

        Returns
        -------
        pd.DataFrame
            Prediction comparison
        """
        model_a = self.load(name, tag_a)
        model_b = self.load(name, tag_b)

        pred_a = model_a.predict(newdata)
        pred_b = model_b.predict(newdata)

        diff = pred_a - pred_b
        pct_diff = (diff / pred_a * 100).where(pred_a != 0, 0)

        return pd.DataFrame({
            'pred_a': pred_a,
            'pred_b': pred_b,
            'diff': diff,
            'pct_diff': pct_diff
        })

    def delete(self, name: str, tag: str) -> None:
        """
        Delete a model version.

        Parameters
        ----------
        name : str
            Model name
        tag : str
            Version tag to delete

        Raises
        ------
        ValueError
            If only one version remains
        """
        versions = self.list_versions(name)
        if len(versions) <= 1:
            raise ValueError(f"Cannot delete the last version of model '{name}'")

        model_dir = self.base_path / name
        pkl_path = model_dir / f"{tag}.pkl"
        json_path = model_dir / f"{tag}.json"

        if pkl_path.exists():
            pkl_path.unlink()
        if json_path.exists():
            json_path.unlink()