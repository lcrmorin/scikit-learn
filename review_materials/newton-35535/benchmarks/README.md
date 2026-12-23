# Binary Hessian block-size benchmark — 23 December 2026

## Finding

4 MiB is a defensible memory cap, but it is not the fastest general choice on this Mac. 1–2 MiB wins on the wider case; 2–4 MiB is close on the tall CPU case with an intercept. On tall Metal inputs, the large 2-versus-4 MiB difference reproduced in a separate run. Treat 2 MiB as a candidate compromise, not a universal optimum: it also blocks the small control case and can add CPU overhead, and 4 MiB is faster on the tall CPU case without an intercept. Do not add device-specific rules from this experiment alone. Lucas selected 2 MiB after these measurements; the local implementation now defaults to 2 MiB. The benchmark results below are unchanged.

## Recorded implementation and scope

These are historical measurements from the isolated December 23 prototype, not a PR-wide before/after comparison. It was based on PR head `d70923dbea4f0d0b79a73e42b163a2ab15e04ef8` plus the original proposal ending at [`a637a17ae`](https://github.com/lcrmorin/scikit-learn/commit/a637a17ae8fd7c4085d1ef5e4dd02210a7dc2460), with the original-12 unblocked rewrite removed. Non-blocked Hessians use `sandwich_dot`, with `X.T @ hess_pointwise` for intercept cross terms. Other proposal changes were identical across variants. The later returned-step copy and scalar-normalization changes are not in these timings.

The benchmark used explicit per-variant sizes, including 2 MiB; only the default constant changed afterward. [Provenance](provenance.json) records the source hashes. The [adaptation patch](standalone-blocking-adaptation.patch) reconstructs the isolated implementation from that original proposal (its default is now 2 MiB; reset only the constant to 4 MiB to match the recorded benchmark source hash). Compiled extensions were reused from the matching local PR build. The portable script below imports the current checkout, so rerunning measures that checkout rather than silently reproducing the old code.

## Method

- Apple M2, 8 GiB RAM; macOS-26.5.2-arm64-arm-64bit.
- PyTorch 2.15.0, NumPy 2.5.2, SciPy 1.18.0, local scikit-learn 1.10.dev0.
- Same PyTorch float32 backend on CPU and Metal; one CPU thread and one BLAS thread. This is not a pure-NumPy or all-core CPU benchmark.
- Seeded Gaussian binary logistic problems; `newton-cholesky`, `alpha=0.01`, `tol=1e-6`, `max_iter=30`. Each case converged in four Newton iterations.
- Data construction and device transfer are outside timing. Two warmups per size, then seven shuffled rounds. Fit times include all solver work. Metal is synchronized around timing. The unblocked control sets the byte target sufficiently large to disable blocking.
- Benchmarks disable MPS fallback. No benchmark or test process ran concurrently with another timed run.
- Compare probabilities on the same first 4,096 observations outside timing; all timed variants must agree within `rtol=2e-5, atol=1e-5` and iteration counts are recorded. This checks numerical agreement, not predictive generalization.
- Full experiment: 336 timed fits. Separate tall-Metal confirmation: 56 timed fits. Raw timings and min/max are retained; seven repetitions on one machine do not establish hardware-wide optimality.

## Median full-fit time (milliseconds)

| Input | Device | Unblocked | 1 MiB | 2 MiB | 4 MiB | 8 MiB | 16 MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 24,000 × 24; intercept | CPU | 5.9 | 6.3 | 6.2 | 5.9 | 5.9 | 5.9 |
| 24,000 × 24; intercept | Metal | 21.4 | 21.0 | 21.1 | 21.5 | 21.3 | 21.4 |
| 200,000 × 100; intercept | CPU | 132.8 | 109.3 | 112.3 | 121.1 | 130.7 | 141.2 |
| 200,000 × 100; intercept | Metal | 204.9 | 131.9 | 133.7 | 138.9 | 137.1 | 172.0 |
| 1,000,000 × 20; intercept | CPU | 180.5 | 176.1 | 173.8 | 173.2 | 176.9 | 192.8 |
| 1,000,000 × 20; intercept | Metal | 401.5 | 220.1 | 210.0 | 403.2 | 389.9 | 388.4 |
| 1,000,000 × 20; no intercept | CPU | 180.7 | 167.8 | 175.8 | 166.6 | 183.6 | 183.3 |
| 1,000,000 × 20; no intercept | Metal | 375.8 | 197.2 | 195.9 | 379.9 | 377.6 | 373.8 |

In the small control, 4/8/16 MiB all select the same non-blocked algorithm; their small timing differences are noise. The 1/2 MiB variants do block it.

## Metal confirmation run (milliseconds)

| Input | Unblocked | 1 MiB | 2 MiB | 4 MiB |
|---|---:|---:|---:|---:|
| 1,000,000 × 20; intercept | 425.6 | 237.1 | 205.3 | 411.9 |
| 1,000,000 × 20; no intercept | 404.5 | 224.7 | 233.5 | 405.4 |

The performance discontinuity is observed, not attributed to a specific Metal kernel or cache threshold. Backend profiling would be needed to explain it.

## Observed peak live Metal tensor growth (MiB)

| Input | Unblocked | 1 MiB | 2 MiB | 4 MiB | 8 MiB | 16 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 24,000 × 24; intercept | 2.72 | 1.47 | 2.72 | 2.72 | 2.72 | 2.72 |
| 200,000 × 100; intercept | 81.94 | 7.90 | 7.90 | 7.97 | 11.97 | 19.97 |
| 1,000,000 × 20; intercept | 97.38 | 40.33 | 40.33 | 40.33 | 40.33 | 40.33 |
| 1,000,000 × 20; no intercept | 97.38 | 40.33 | 40.33 | 40.33 | 40.33 | 40.33 |

Memory is measured in separate untimed fits by querying live MPS allocations at sklearn Python line/return boundaries, relative to live memory before fit after cache cleanup. It can miss native-operation peaks and does not measure reserved driver memory or process RSS. Other fit temporaries dominate some cases, so reducing the weighted block below 4 MiB need not lower the full-fit peak further. CPU peak RSS was not measured; the theoretical weighted temporary size is recorded separately in raw results. The MiB setting is not a whole-fit memory limit.

## Correctness checks

- 81 focused tests passed, zero failures/errors/skips. Existing binomial gradient/Hessian parity cases run with a 16-byte target to force blocking even on their tiny fixtures; the partial-final-block regression also runs.
- Block instrumentation confirms 32 PyTorch CPU calls, 16 Metal calls, and 33 strict Array API calls. Coverage includes intercept/no-intercept, weights, L2, precomputed predictions and supported float32/64 combinations; Metal is float32 only.
- sklearn's test helper requires `PYTORCH_ENABLE_MPS_FALLBACK=1` to admit MPS cases. Validation uses that flag but raises on actual fallback warnings; none occurred. Timed benchmarks keep the flag disabled. Two unrelated pytest parametrization-deprecation warnings remain.
- All 392 timed fits retained the reference iteration count; maximum checked probability difference across the initial and confirmation runs was **1.79e-07**.
- Initial smoke and validation attempts are retained: one runner conversion error was corrected by moving `n_iter_` to CPU before reading it; the first validation attempt skipped MPS because of the shared helper's flag requirement. These are harness issues, not estimator regressions.

## Files and reproduction

- [Portable benchmark](benchmark.py), [initial results](results.jsonl), [Metal confirmation](confirm-metal.jsonl), [summary](summary.csv).
- [Environment](results.metadata.json), [confirmation environment](confirm-metal.metadata.json), [hardware](hardware.json), [blocked-call evidence](validation-block-calls.json).
- [Current branch validation](../validation.md) distinguishes integrated checks from the historical benchmark.

From the repository root, after building this branch and installing PyTorch:

```sh
python review_materials/newton-35535/benchmarks/benchmark.py --devices cpu mps --rounds 7 --output new-block-results.jsonl
python review_materials/newton-35535/benchmarks/benchmark.py --devices mps --cases 2 3 --sizes unblocked 1 2 4 --rounds 7 --output new-metal-confirmation.jsonl
```

To force blocking on the small existing fixtures:

```sh
python review_materials/newton-35535/run_checks.py --metal --block-bytes 16 -q sklearn/linear_model/tests/test_linear_loss.py -k 'sandwich_dot_blocked_partial_block or (test_gradient_hessian_array_api and HalfBinomialLoss and (array_api_strict or (torch and (cpu or mps))))'
```

Use a new output filename; the benchmark refuses to overwrite results. CPU-only runs use `--devices cpu`; Metal runs fail explicitly if Metal is unavailable. Runtime library/source paths are omitted from the published historical metadata; measurements and dependency versions are preserved. No company-level or other real datasets are used.
