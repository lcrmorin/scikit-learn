"""Run focused checks for the personal review branch, including forced blocking."""

# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402 -- configure Array API dispatch before importing dependencies.

import argparse
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--metal", action="store_true")
parser.add_argument("--block-bytes", type=int)
args, pytest_args = parser.parse_known_args()
os.environ["SCIPY_ARRAY_API"] = "1"
os.environ["SKLEARN_RUN_FLOAT32_TESTS"] = "1"
os.environ["SKLEARN_SKIP_NETWORK_TESTS"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1" if args.metal else "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch
from threadpoolctl import threadpool_limits

from sklearn.linear_model import _linear_loss

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
if args.metal and not torch.backends.mps.is_available():
    raise RuntimeError("Metal requested but unavailable; do not silently skip it")
if args.block_bytes is not None:
    if args.block_bytes <= 0:
        parser.error("--block-bytes must be positive")
    _linear_loss._BINARY_HESSIAN_WEIGHTED_X_MAX_BYTES = args.block_bytes
if args.metal:
    pytest_args += [
        "-W",
        "error:.*fall back.*:UserWarning",
        "-W",
        "error:.*fallback.*:UserWarning",
    ]
with threadpool_limits(limits=1):
    raise SystemExit(pytest.main(pytest_args))
