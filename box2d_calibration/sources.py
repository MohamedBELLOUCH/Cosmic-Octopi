"""Reward sources and output locations for Box2D calibration and diagnostics."""

import json

import numpy as np


def synthetic_test(config):
    enabled = config.get("synthetic_test", False)
    if type(enabled) is not bool:
        raise ValueError("synthetic_test must be true or false")
    return enabled


def result_directory(folder, config=None):
    if config is None:
        config = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    return folder / "synthetic" if synthetic_test(config) else folder


def read_calibration(path, env_id):
    if not path.is_file():
        raise FileNotFoundError(f"Calibration matrix not found at {path} for {env_id}.")
    artifact = json.loads(path.read_text(encoding="utf-8"))
    matrix = np.asarray(artifact.get(env_id), dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{path} must contain a finite 4 x 4 {env_id} matrix")
    if artifact.get("process_id", "ou") not in ("ou", "peral_verhulst", "cir"):
        raise ValueError(f"Unsupported reward process in {path}")
    size = artifact.get("model_size_kib")
    if type(size) not in (float, int) or not np.isfinite(size) or size <= 0:
        raise ValueError("The calibration must contain a positive model_size_kib")
    return artifact


def load_test_xi(folder, config, env_id):
    name = config.get("synthetic_xi_file", "../Xi_matrices/Xi_test.json")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("synthetic_xi_file must be a path to a test matrix")
    path = (folder / name).resolve()
    artifact = read_calibration(path, env_id)
    if artifact.get("synthetic") is not True:
        raise ValueError(f"{path} must be marked synthetic for a synthetic test")
    return path, artifact
