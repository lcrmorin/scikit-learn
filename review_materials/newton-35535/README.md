# Newton–Cholesky review proposals — PR #35535

Personal discussion branch: [`newton-review-shareable-dec23`](https://github.com/lcrmorin/scikit-learn/tree/newton-review-shareable-dec23). Prepared on 23 December 2026 against [PR head `d70923dbe`](https://github.com/scikit-learn/scikit-learn/commit/d70923dbea4f0d0b79a73e42b163a2ab15e04ef8). This branch does not update [PR #35535](https://github.com/scikit-learn/scikit-learn/pull/35535) or claim maintainer approval.

The 20 numbered commits follow the four lists below. Numbers now follow Git order within the agreed four lists. Each title displays its earlier evaluation prefix (`DOC4`, `FIX3`, `PERF3`, `TST3`, etc.); the ratings are unchanged and are not measurements or CI results. Extended explanations remain in each linked commit message. A final, unnumbered support commit contains this guide, synthetic benchmark evidence and the fork-only CI workflow; it is not part of an upstream package proposal.

## Proposed scope

Lists 1–2 form the smaller review set, ending at [`152e05281`](https://github.com/lcrmorin/scikit-learn/commit/152e0528109ad2b87e80866aaa32f539bf3b9509). [Compare only this set](https://github.com/lcrmorin/scikit-learn/compare/d70923dbea4f0d0b79a73e42b163a2ab15e04ef8...152e0528109ad2b87e80866aaa32f539bf3b9509). They cover Newton–Cholesky correctness, direct review cleanup and relevant tests. L-BFGS is tested where Newton–Cholesky uses it as fallback; standalone L-BFGS behavior is not a new feature objective. The new host-weight test is limited to Newton–Cholesky. Commit 09 uses a general coefficient-backend condition; it also changes NumPy Newton-CG initialization and has focused multiclass/warm-start validation.

List 3 is deferred: alpha/C normalization affects multiple solvers; recovery expectations await [#34339](https://github.com/scikit-learn/scikit-learn/pull/34339). List 4 is separate performance work. Multinomial preallocation (19) and binary blocking (20) are not required for the correctness review set. All remain on this personal branch for inspection. Select commits rather than submitting the entire branch upstream.

Package changes relative to the PR base, excluding this support folder/workflow:

| Selection | Source and inline documentation | Tests | Files |
|---|---:|---:|---:|
| Lists 1–2 | +38 / −22 | +168 / −7 | 6 |
| All four lists | +103 / −44 | +277 / −20 | 6 |

No new package files, public parameters or shared test fixtures are introduced. Existing contributing/history files are unchanged. Rebase against the latest upstream branch and rerun its required CI before an upstream update; these checks concern the recorded PR base.

## 1. Minimal documentation — 01–06

| Commit | Change | Review points |
|---|---|---|
| [`DOC4 [01]`](https://github.com/lcrmorin/scikit-learn/commit/20dfb53ba0ecbc1551b4417e1725254f88c9b194) | Input precision in line search | [1](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4847840967), [7](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899210082) |
| [`DOC4 [02]`](https://github.com/lcrmorin/scikit-learn/commit/dc269e5345484da65385be61e66d700ede66e0d9) | NumPy buffers and full-size derivatives | [2](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4847938696), [9](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899319853) |
| [`DOC4 [03]`](https://github.com/lcrmorin/scikit-learn/commit/a1a34f5bcf57271d669db4ce9dfac957d4c98ffd) | Multinomial axes and layout-dependent views | [10](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899338786), [11](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899353794), [13](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899437203) |
| [`DOC4 [04]`](https://github.com/lcrmorin/scikit-learn/commit/78f85ea577619d33c0b38912b0bd86831a07bf68) | Inverse-norm estimate versus full inverse | [3](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899069782) |
| [`DOC4 [05]`](https://github.com/lcrmorin/scikit-learn/commit/88f1d61661f8336939b783077a39a731fe21c563) | Backend-neutral gradient return wording | [17](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899567559) |
| [`DOC4 [06]`](https://github.com/lcrmorin/scikit-learn/commit/959b4cb2e90d946f2faa2d06119d0b799f84e8eb) | Clarify the existing convergence assertion | [26](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899815417) |

## 2. Newton–Cholesky implementation, then tests — 07–15

| Commit | Change | Review points |
|---|---|---|
| [`FIX3 [07]`](https://github.com/lcrmorin/scikit-learn/commit/a298d6b9a396bf23d610f9bf3f490daa52c884c7) | Correct private coefficient packing and fallback handoff | [8](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899282483) |
| [`FIX3 [08]`](https://github.com/lcrmorin/scikit-learn/commit/21fb4b069926cea08c351d4038e2778734a57ea1) | Match NumPy signed-curvature normalization | [18](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899579875), [20](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899613946), [23](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899744405) |
| [`PERF3 [09]`](https://github.com/lcrmorin/scikit-learn/commit/c656ae7c53cd7ff6a087db2a0eab04ea987834d7) | Use Fortran order for NumPy multiclass coefficients | [22](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899735176) |
| [`PERF3 [10]`](https://github.com/lcrmorin/scikit-learn/commit/51eb56635550a5389e651ae6caa55df7ae696aa5) | Skip unused NumPy device lookup | [19](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899589951) |
| [`PERF3 [11]`](https://github.com/lcrmorin/scikit-learn/commit/1a41799d2f18b197def34f9331e6e9b75fe4ead2) | Shorten identity lifetime and copy out the returned step | [4](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899110051), [6](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899161603), [32](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789656) |
| [`TST3 [12]`](https://github.com/lcrmorin/scikit-learn/commit/6e155fcb6335ce2b797951459bee784159ff693b) | Check host/device weights for Newton–Cholesky | [25](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899797377) |
| [`TST3 [13]`](https://github.com/lcrmorin/scikit-learn/commit/15119e6a445f11ad8e31ba98f551f17a6d24e0e1) | Check step padding and zero-curvature handling | [12](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899401278), [14](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899484797), [15](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899492498) |
| [`TST3 [14]`](https://github.com/lcrmorin/scikit-learn/commit/82eae92d67149cb86adad7c453ebe6aac03dd136) | Add the missing CuPy float32 combination | [30](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4900004834) |
| [`TST3 [15]`](https://github.com/lcrmorin/scikit-learn/commit/152e0528109ad2b87e80866aaa32f539bf3b9509) | Use the shared seed for direct derivative comparisons | [35](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789735) |

## 3. Deferred work — 16–18

| Commit | Change | Review points |
|---|---|---|
| [`FIX3 [16]`](https://github.com/lcrmorin/scikit-learn/commit/cad6b22f7ff93f27133cd3889a162c0187e36f95) | Normalize NumPy alpha/C scalars on non-NumPy backends | [16b](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899542654) |
| [`TST3 [17]`](https://github.com/lcrmorin/scikit-learn/commit/68c24ba1ef73c60635f0d9ea7acf2cd2297e341b) | Separate zero-column and duplicate-column recovery fixtures | [27](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899859119), [29](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899967629) |
| [`TST3 [18]`](https://github.com/lcrmorin/scikit-learn/commit/d2ccbca65aee18eace6c72abb0e443515e70fa34) | Shared seed for the deferred zero-column recovery fixture | [35](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789735) |

## 4. Separate performance proposals — 19–20

| Commit | Change | Review points |
|---|---|---|
| [`PERF2 [19]`](https://github.com/lcrmorin/scikit-learn/commit/7c304930bcdd1e54f4b516a5163fcd757837598b) | Preallocate the multinomial Hessian and separate intercept terms | [21](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899681416), [33](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789687), [34](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789711) |
| [`PERF1 [20]`](https://github.com/lcrmorin/scikit-learn/commit/22bba1b1f4df1fa03ff3ddb32d8db360f9a39447) | Block binary Hessians with a private 2 MiB target | Separate proposal |

## Previous numbering

The earlier renumbering changed only titles and review references. Commit 09 has since been generalized and tested; its latest validation is recorded below. The [previous branch snapshot](https://github.com/lcrmorin/scikit-learn/tree/newton-review-dec23-before-renumber) preserves the old links and tested history. IDs 01–06, 12–15 and 20 are unchanged.

| Previous ID | Current title prefix |
|---|---|
| 08 | `FIX3 [07]` |
| 10 | `FIX3 [08]` |
| 07 | `PERF3 [09]` |
| 09 | `PERF3 [10]` |
| 16 | `PERF3 [11]` |
| 17 | `FIX3 [16]` |
| 18 | `TST3 [17]` |
| 19 | `TST3 [18]` |
| 11 | `PERF2 [19]` |

## Validation and decisions still open

- [Validation record](validation.md): the latest commit-09 change passed 382 focused Newton-CG/multiclass/warm-start cases, with 192 unavailable-backend skips. Earlier full-set results, baseline reproductions and exclusions are preserved separately. Test counts are parametrized cases, not new functions.
- [Benchmark](benchmarks/README.md): 2 MiB was selected from CPU/Metal measurements; it is not universally fastest. Raw timings, environment and reconstruction provenance are included. Historical block-size measurements are not claimed as timings of this full reorganized branch.
- [Personal CI workflow](../../.github/workflows/newton-review.yml) runs CPU checks. Its separate standalone L-BFGS CV diagnostic is non-gating; its failures remain visible in uploaded results. No CUDA, MPS, XPU or dpnp-GPU coverage is implied by that workflow. See [runs](https://github.com/lcrmorin/scikit-learn/actions/workflows/newton-review.yml?query=branch%3Anewton-review-shareable-dec23).
- The condition-number rule is unchanged. The full inverse still has quadratic storage; commit 11 shortens temporary-buffer lifetimes but does not replace the algorithm or guarantee allocator-reserved memory is returned to the OS.
- Commit 08 matches the existing NumPy curvature normalization. It does not choose a new policy for negative-total-weight regularization.
- Discussion for deferred 16: `tol` could merit a separate scalar-compatibility check; no new `tol` failure is established here, and tolerance handling is unchanged. NumPy's existing scalar arithmetic is preserved.
- Original weighted-X/intercept prototype 12 remains available in the [old proposal](https://github.com/lcrmorin/scikit-learn/commit/a637a17ae8fd7c4085d1ef5e4dd02210a7dc2460) and is omitted here. The numbering above belongs to the revised lists.

## Building and checking

Use the repository's [development setup](../../doc/developers/development_setup.rst). In an environment with PyTorch, array-api-strict and the build/test dependencies installed:

```sh
python -m pip install --no-build-isolation -e .
python review_materials/newton-35535/run_checks.py -q sklearn/linear_model/_glm/tests/test_newton_solver.py sklearn/linear_model/tests/test_linear_loss.py sklearn/linear_model/tests/test_logistic.py -k 'not cuda and not xpu and not gpu and not mps and not (test_logistic_regression_cv_array_api_compliance and lbfgs)'
```

On an Apple Silicon Mac with Metal available, add `--metal` and select `-k mps` for the Metal matrix. The runner errors if Metal is unavailable and treats actual CPU-fallback warnings as errors. Remove the standalone L-BFGS CV exclusion to reproduce the broader diagnostic suite. Benchmark commands are in the linked study; they use synthetic data only.

This pull request includes code written with the assistance of AI. The code has not yet been reviewed by a human.
