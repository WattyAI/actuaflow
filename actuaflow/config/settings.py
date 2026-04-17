"""
Configuration Module

Defines ActuaFlow system configuration and defaults.

Provides:
- ActuaFlowSettings pydantic settings class
- Environment variable support

Author: Michael Watson
License: MPL-2.0
"""

from typing import Optional
from pydantic_settings import BaseSettings


class ActuaFlowSettings(BaseSettings):
    """
    Application configuration settings.

    Parameters
    ----------
    n_jobs : int
        CPU parallelism level.
    cache_size : int
        Cache item limit.
    log_level : str
        Logging verbosity.
    """
    n_jobs: int = -1
    cache_size: int = 128
    log_level: str = "INFO"
    log_file: Optional[str] = None
    default_family: str = "poisson"
    default_link: str = "log"
    max_iterations: int = 100
    model_cache_dir: str = "~/.actuaflow/models"
    audit_log_path: str = "~/.actuaflow/audit.jsonl"

    # Rust engine dispatch threshold (rows)
    rust_threshold: int = 50_000

    class Config:
        """Config class in ActuaFlow."""
        env_prefix = "ACTUAFLOW_"


settings = ActuaFlowSettings()  # module-level singleton
