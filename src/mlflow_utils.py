"""MLflow configuration helper that reads credentials from env or .dvc/config.local."""

from __future__ import annotations

import configparser
import os
from pathlib import Path

import mlflow

DEFAULT_TRACKING_URI = "https://dagshub.com/daud77245/QuietWatch.mlflow"


def configure_mlflow(experiment_name: str = "QuietWatch") -> str:
    """Configure MLflow tracking URI and credentials, returning the active URI."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)

    if not os.environ.get("MLFLOW_TRACKING_USERNAME"):
        user = os.environ.get("DAGSHUB_USER")
        token = os.environ.get("DAGSHUB_TOKEN")
        if not (user and token) and Path(".dvc/config.local").exists():
            cfg = configparser.ConfigParser()
            cfg.read(".dvc/config.local")
            for sec in cfg.sections():
                if "dagshub" in sec:
                    user = cfg.get(sec, "user", fallback=None)
                    token = cfg.get(sec, "password", fallback=None)
                    break
        if user and token:
            os.environ["MLFLOW_TRACKING_USERNAME"] = user
            os.environ["MLFLOW_TRACKING_PASSWORD"] = token

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return uri
