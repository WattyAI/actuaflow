"""Retry utilities for resilient model operations."""

from __future__ import annotations

import functools
import random
import time
from typing import Callable, TypeVar

from actuaflow.exceptions import ModelFitError

F = TypeVar("F", bound=Callable[..., object])


def retry_on_convergence(max_attempts: int = 3, jitter_scale: float = 0.5):
    """Decorator that retries a function on convergence failures.

    This decorator is intended for GLM fit loops where non-convergence
    may occur intermittently due to numerical instability. It retries
    the wrapped function and adds random jitter on each retry.

    Parameters
    ----------
    max_attempts : int
        Maximum number of attempts (default 3)
    jitter_scale : float
        Scale of random jitter added to floating hyperparameters.
    """

    def decorator(func: F) -> F:
        """decorator method.

        Parameters
        ----------
        func : F
            Description of func.

        Returns
        -------
        F
            Method return value.

        Raises
        ------
        last_exc
            Raised when an error condition occurs."""

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            """wrapper method.

            Parameters
            ----------
            *args : tuple
                Description of *args.
            **kwargs : dict
                Description of **kwargs.

            Returns
            -------
            Any
                Method return value.

            Raises
            ------
            last_exc
                Raised when an error condition occurs."""
            attempt = 1
            last_exc = None
            while attempt <= max_attempts:
                try:
                    return func(*args, **kwargs)
                except ModelFitError as exc:
                    last_exc = exc
                    if attempt == max_attempts:
                        raise

                    # Add jitter to kwargs for potential stability
                    if "jitter" in kwargs and isinstance(kwargs["jitter"], (int, float)):
                        kwargs["jitter"] += (random.random() - 0.5) * jitter_scale

                    sleep_time = 2 ** attempt * 0.1
                    time.sleep(sleep_time)
                    attempt += 1

            if last_exc is not None:
                raise last_exc

        return wrapper  # type: ignore

    return decorator
