"""Context managers for model fitting workflows."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

import pandas as pd


@contextmanager
def model_fitting_context(model, data: pd.DataFrame) -> Generator[object, None, None]:
    """Context manager that validates input and resets model on exceptions.

    Parameters
    ----------
    model : object
        GLM-like model with _validate_data and _reset_state methods.
    data : pd.DataFrame
        Dataset to fit the model on.

    Yields
    ------
    model
        The same model instance, to be used inside the context.

    Behavior
    --------
    - Validates data using model._validate_data() before running user code.
    - If an exception occurs, calls model._reset_state() and re-raises.
    """
    if not hasattr(model, "_validate_data") or not callable(model._validate_data):
        raise AttributeError("Model does not implement _validate_data")

    model._validate_data(data)

    try:
        yield model
    except Exception:
        if hasattr(model, "_reset_state") and callable(model._reset_state):
            model._reset_state()
        raise
