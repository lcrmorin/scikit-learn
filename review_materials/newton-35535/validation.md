# Validation — 23 December 2026

## Latest change: general allocation condition in commit 09

[`PERF3 [09]`](https://github.com/lcrmorin/scikit-learn/commit/c656ae7c53cd7ff6a087db2a0eab04ea987834d7) now uses `coef_as_xp and not _is_numpy_namespace(xp)`. NumPy multiclass initialization uses the existing Fortran-order allocation, including Newton-CG; non-NumPy backends retain native allocation. This is a one-line implementation change. No tests, tolerances or shared fixtures were modified.

On the assembled branch with this patch, **382 passed, 192 skipped, zero failures/errors** in the existing logistic test module. The selection includes Newton-CG cases, multiclass solver comparisons with and without regularization, multinomial cross-validation, identifiability, and Newton-CG/Newton-Cholesky warm starts. The 192 skips are 64 unavailable-CuPy and 128 unavailable-dpnp cases. The new committed `_logistic.py` was verified byte-for-byte against the tested working-tree source. The assembled package ref is `22bba1b1f`.

```sh
python review_materials/newton-35535/run_checks.py -q sklearn/linear_model/tests/test_logistic.py -k '(newton-cg or solvers_multiclass or multinomial_cv_iris or (warm_start and newton-cholesky)) and not cuda and not xpu and not gpu and not mps'
```

This focused follow-up ran on CPU; no new CUDA, XPU, dpnp GPU or Metal claim is made. Ruff 0.12.2 and formatting checks passed for the changed file. The broader results below predate this allocation change and remain historical evidence, rather than a rerun of the latest branch.

## Earlier validation, before generalizing commit 09

Commit titles were renumbered after these runs. The table retains the actual tested refs. The corresponding refs after that renumbering were `8b028a4fa` (core) and `740d9cfde` (assembled). Every old/new package commit pair has an identical Git tree; no source or test change, or new test run, is implied by renumbering.

The package source refs are recorded in [commits.json](commits.json); machine-readable counts and failing case IDs are in [validation.json](validation.json). Counts below are parametrized test cases, not numbers of newly added functions. These are local results, not upstream CI results.

## Independent review set and assembled branch

Apple M2, 8 GiB RAM, macOS 26.5.2; Python 3.12.2, NumPy 2.5.2, SciPy 1.18.0, PyTorch 2.15.0. CPU libraries and PyTorch were limited to one thread. Strict Array API device1, NumPy, PyTorch CPU and Metal were exercised where parametrized. Metal supports float32 here; no float64-Metal support is claimed. The build reuses compatible compiled extensions from the same PR base; these changes are Python-only. Fork CI builds from source separately.

| Selection | Source ref | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| Lists 1–2 independently | `3cd6a7e52` | 2584 | 0 | 1001 |
| All four lists | `36ed32618` | 2635 | 0 | 1001 |
| Forced 16-byte binary blocks | Same assembled implementation | 81 | 0 | 0 |

The first two runs selected the three changed test modules and excluded CUDA, XPU, other GPU identifiers, and **standalone L-BFGS CV compliance**. Newton-to-L-BFGS fallback tests remain included. The 1,001 skips consist of 661 unavailable-dpnp cases, 331 unavailable-CuPy cases and nine existing solver/dependency skips. CPU-fallback warnings were errors in the Metal runs. These are focused suites, not the entire scikit-learn suite.

```sh
python review_materials/newton-35535/run_checks.py --metal -q sklearn/linear_model/_glm/tests/test_newton_solver.py sklearn/linear_model/tests/test_linear_loss.py sklearn/linear_model/tests/test_logistic.py -k 'not cuda and not xpu and not gpu and not (test_logistic_regression_cv_array_api_compliance and lbfgs)'
```

The forced-block command is in the [benchmark README](benchmarks/README.md). It exercises tiny fixtures that would otherwise stay unblocked, including the final partial block, intercepts, weights and regularization. The new returned-step ownership test fails before the copy fix; after the fix it passes on the available strict, PyTorch CPU and Metal combinations. The 48 deferred scalar/grid cases pass; 38 failed in the pre-fix comparison. These validate fixes without claiming new coverage for every estimator/backend combination.

## Existing standalone L-BFGS diagnostic

The separate float32 CV diagnostic has **6 failed, 42 passed and 16 skipped**, both on the unchanged PR base `d70923dbe` and on the assembled branch. All six fail in `lr_cv_np.fit`, before execution of the corresponding backend fit: SciPy L-BFGS reports `ABNORMAL` after 15 iterations, raised as `ConvergenceWarning` by the test. They are the two multiclass, string-target, unweighted cases (`refit=True/False`) repeated under strict device1, torch CPU and torch MPS parameters. MPS in the case name does not make this a Metal solver failure.

The exact failing names match between base and branch. No xfail was added and no tolerance or iteration budget was relaxed. This numerical/convergence investigation is outside the Newton review scope; it remains visible as a separate non-gating diagnostic in the personal CI workflow.

```sh
python review_materials/newton-35535/run_checks.py --metal -q sklearn/linear_model/tests/test_logistic.py -k 'test_logistic_regression_cv_array_api_compliance and float32 and lbfgs and (array_api_strict or cpu or mps)'
```

## Additional checks and limits

- Repository-pinned Ruff 0.12.2 checks and formatting pass for the six changed package files and the two public Python helpers; `git diff --check` passes.
- The benchmark reconstruction patch reproduces the recorded source hash when the original 4 MiB default is restored. Historical numerical records contain 392 timed fits and unchanged iteration counts. The current portable runner imports this checkout, not a hidden old runtime.
- CuPy/CUDA, XPU and dpnp physical-device checks were not run during this preparation. Adding the CuPy float32 case does not establish that it has passed on CUDA. The fork workflow covers CPU only; manual Metal evidence is separate.
- The 2 MiB choice is supported by the linked local block-size study, not a universal optimum or a measured whole-fit memory cap. CPU peak RSS and CUDA performance remain unmeasured.
- Check the [personal workflow runs](https://github.com/lcrmorin/scikit-learn/actions/workflows/newton-review.yml?query=branch%3Anewton-review-shareable-dec23) for actual hosted results. A green Newton job does not mean the separate L-BFGS diagnostic or all upstream CI jobs passed.
