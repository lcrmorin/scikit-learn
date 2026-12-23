"""Compare binary Hessian block sizes on the checked-out review branch."""

# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402 -- configure Array API dispatch before importing dependencies.
import os

os.environ["SCIPY_ARRAY_API"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import argparse
import gc
import hashlib
import json
import platform
import random
import statistics
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_info, threadpool_limits

import sklearn
from sklearn import config_context
from sklearn.linear_model import LogisticRegression, _linear_loss

CASES = [
    (24_000, 24, True),
    (200_000, 100, True),
    (1_000_000, 20, True),
    (1_000_000, 20, False),
]
SIZES = [None, 1, 2, 4, 8, 16]


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def select_size(size):
    _linear_loss._BINARY_HESSIAN_WEIGHTED_X_MAX_BYTES = (
        2**60 if size is None else int(size * 1024**2)
    )


def run_case(device, case_id, rounds, warmups, output):
    n, p, intercept = CASES[case_id]
    rng = np.random.default_rng(20261223 + case_id)
    x_np = rng.standard_normal((n, p), dtype=np.float32)
    beta = rng.standard_normal(p).astype(np.float32) / np.sqrt(p)
    logits = x_np @ beta + (0.25 if intercept else 0)
    probs = 1 / (1 + np.exp(-logits))
    y_np = (rng.random(n) < probs).astype(np.float32)
    X, y = torch.tensor(x_np, device=device), torch.tensor(y_np, device=device)
    del x_np, y_np, probs, logits
    sync(device)

    def fit():
        return LogisticRegression(
            solver="newton-cholesky",
            alpha=0.01,
            fit_intercept=intercept,
            tol=1e-6,
            max_iter=30,
        ).fit(X, y)

    def prediction(model):
        return model.predict_proba(X[:4096]).detach().cpu().numpy()

    select_size(None)
    baseline = fit()
    ref = prediction(baseline)
    ref_iter = baseline.n_iter_.detach().cpu().tolist()
    del baseline
    records = {
        size: {"times": [], "max_probability_difference": 0.0, "iterations_match": True}
        for size in SIZES
    }

    # Warm each distinct block shape before randomized paired rounds.
    for size in SIZES:
        select_size(size)
        for _ in range(warmups):
            model = fit()
            sync(device)
            pred = prediction(model)
            np.testing.assert_allclose(pred, ref, rtol=2e-5, atol=1e-5)
            del model
    schedule_rng = random.Random(603 + case_id)
    for round_id in range(rounds):
        order = SIZES.copy()
        schedule_rng.shuffle(order)
        for size in order:
            select_size(size)
            sync(device)
            start = time.perf_counter()
            model = fit()
            sync(device)
            elapsed = time.perf_counter() - start
            pred = prediction(model)
            np.testing.assert_allclose(pred, ref, rtol=2e-5, atol=1e-5)
            row = records[size]
            row["times"].append(elapsed)
            row["max_probability_difference"] = max(
                row["max_probability_difference"], float(np.max(np.abs(pred - ref)))
            )
            row["iterations_match"] &= model.n_iter_.detach().cpu().tolist() == ref_iter
            del model
        print(
            json.dumps({"progress": [device, case_id, round_id + 1, rounds]}),
            flush=True,
        )

    for size in SIZES:
        select_size(size)
        row = records[size]
        # Memory tracing is a separate untimed fit, at Python line boundaries.
        # This observes live tensor allocations, not allocator/driver reservations.
        if device == "mps":
            gc.collect()
            sync(device)
            torch.mps.empty_cache()
            base_live = torch.mps.current_allocated_memory()
            peak = [base_live]

            def tracer(frame, event, arg):
                if event == "call":
                    return tracer if "/sklearn/" in frame.f_code.co_filename else None
                if event in ("line", "return"):
                    peak[0] = max(peak[0], torch.mps.current_allocated_memory())
                return tracer

            sys.settrace(tracer)
            try:
                model = fit()
                sync(device)
                peak[0] = max(peak[0], torch.mps.current_allocated_memory())
            finally:
                sys.settrace(None)
            row["observed_peak_live_tensor_growth_mib"] = (
                peak[0] - base_live
            ) / 1024**2
            del model
        block_rows = n if size is None else max(1, int(size * 1024**2) // (p * 4))
        blocked = block_rows + 2 * p < n
        row.update(
            device=device,
            case_id=case_id,
            rows=n,
            features=p,
            intercept=intercept,
            block_mib=size,
            blocked=blocked,
            block_rows=min(n, block_rows) if blocked else n,
            weighted_temporary_mib=(min(n, block_rows) if blocked else n)
            * p
            * 4
            / 1024**2,
            median_seconds=statistics.median(row["times"]),
            min_seconds=min(row["times"]),
            max_seconds=max(row["times"]),
            reference_iterations=ref_iter,
        )
        row["paired_change_vs_unblocked_pct"] = statistics.median(
            [(t / b - 1) * 100 for t, b in zip(row["times"], records[None]["times"])]
        )
        with output.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({"result": row}), flush=True)


def main():
    global SIZES
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    parser.add_argument("--cases", nargs="+", type=int, default=list(range(4)))
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["unblocked", "1", "2", "4", "8", "16"],
        choices=["unblocked", "1", "2", "4", "8", "16"],
    )
    parser.add_argument("--output", type=Path, default=Path("new-block-results.jsonl"))
    args = parser.parse_args()
    SIZES = [None if s == "unblocked" else int(s) for s in args.sizes]
    if None not in SIZES:
        parser.error("Include unblocked for the paired reference")
    if args.output.exists():
        raise FileExistsError(f"Preserve previous results: {args.output}")
    if "mps" in args.devices and not torch.backends.mps.is_available():
        raise RuntimeError("Metal unavailable: do not substitute CPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    metadata = dict(
        platform=platform.platform(),
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        sklearn_path=sklearn.__file__,
        devices=args.devices,
        cases=args.cases,
        rounds=args.rounds,
        warmups=args.warmups,
        sizes_mib=SIZES,
        dtype="float32",
        torch_threads=torch.get_num_threads(),
        mps_fallback=False,
        source_sha256=hashlib.sha256(
            Path(_linear_loss.__file__).read_bytes()
        ).hexdigest(),
    )
    with (
        threadpool_limits(limits=1),
        config_context(array_api_dispatch=True),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error")
        metadata["threadpools"] = threadpool_info()
        args.output.with_suffix(".metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )
        for case in args.cases:
            for device in args.devices:
                run_case(device, case, args.rounds, args.warmups, args.output)
                gc.collect()
                if device == "mps":
                    torch.mps.empty_cache()


if __name__ == "__main__":
    main()
