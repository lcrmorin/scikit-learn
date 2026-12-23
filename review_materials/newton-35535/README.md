# Newton–Cholesky review proposals — PR #35535

Personal discussion branch: [`newton-review-shareable-dec23`](https://github.com/lcrmorin/scikit-learn/tree/newton-review-shareable-dec23). Prepared on 23 December 2026 against [PR head `d70923dbe`](https://github.com/scikit-learn/scikit-learn/commit/d70923dbea4f0d0b79a73e42b163a2ab15e04ef8). This branch does not update [PR #35535](https://github.com/scikit-learn/scikit-learn/pull/35535) or claim maintainer approval.

The 20 numbered commits follow the four lists below. IDs are stable references, not chronological positions. Extended explanations remain in each linked commit message. A final, unnumbered support commit contains this guide, synthetic benchmark evidence and the fork-only CI workflow; it is not part of an upstream package proposal.

## Proposed scope

Lists 1–2 form the smaller review set, ending at [`3cd6a7e52`](https://github.com/lcrmorin/scikit-learn/commit/3cd6a7e5225d322f0015118903f2e4819e9cf62a). [Compare only this set](https://github.com/lcrmorin/scikit-learn/compare/d70923dbea4f0d0b79a73e42b163a2ab15e04ef8...3cd6a7e5225d322f0015118903f2e4819e9cf62a). They cover Newton–Cholesky correctness, direct review cleanup and relevant tests. L-BFGS is tested where Newton–Cholesky uses it as fallback; standalone L-BFGS behavior is not a new feature objective. The new host-weight test is limited to Newton–Cholesky.

List 3 is deferred: alpha/C normalization affects multiple solvers; recovery expectations await [#34339](https://github.com/scikit-learn/scikit-learn/pull/34339). List 4 is separate performance work. Multinomial preallocation (11) and binary blocking (20) are not required for the correctness review set. All remain on this personal branch for inspection. Select commits rather than submitting the entire branch upstream.

Package changes relative to the PR base, excluding this support folder/workflow:

| Selection | Source and inline documentation | Tests | Files |
|---|---:|---:|---:|
| Lists 1–2 | +38 / −22 | +168 / −7 | 6 |
| All four lists | +103 / −44 | +277 / −20 | 6 |

No new package files, public parameters or shared test fixtures are introduced. Existing contributing/history files are unchanged. Rebase against the latest upstream branch and rerun its required CI before an upstream update; these checks concern the recorded PR base.

## 1. Minimal documentation

| Commit | Change | Review points |
|---|---|---|
| [01 · 20dfb53ba](https://github.com/lcrmorin/scikit-learn/commit/20dfb53ba0ecbc1551b4417e1725254f88c9b194) | Input precision in line search | [1](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4847840967), [7](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899210082) |
| [02 · dc269e534](https://github.com/lcrmorin/scikit-learn/commit/dc269e5345484da65385be61e66d700ede66e0d9) | NumPy buffers and full-size derivatives | [2](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4847938696), [9](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899319853) |
| [03 · a1a34f5bc](https://github.com/lcrmorin/scikit-learn/commit/a1a34f5bcf57271d669db4ce9dfac957d4c98ffd) | Multinomial axes and layout-dependent views | [10](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899338786), [11](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899353794), [13](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899437203) |
| [04 · 78f85ea57](https://github.com/lcrmorin/scikit-learn/commit/78f85ea577619d33c0b38912b0bd86831a07bf68) | Inverse-norm estimate versus full inverse | [3](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899069782) |
| [05 · 88f1d6166](https://github.com/lcrmorin/scikit-learn/commit/88f1d61661f8336939b783077a39a731fe21c563) | Backend-neutral gradient return wording | [17](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899567559) |
| [06 · 959b4cb2e](https://github.com/lcrmorin/scikit-learn/commit/959b4cb2e90d946f2faa2d06119d0b799f84e8eb) | Clarify the existing convergence assertion | [26](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899815417) |

## 2. Newton–Cholesky implementation, then tests

| Commit | Change | Review points |
|---|---|---|
| [08 · 5cd25a828](https://github.com/lcrmorin/scikit-learn/commit/5cd25a828a27350efd89acd0c1868e0a75e7ae27) | Correct private coefficient packing and fallback handoff | [8](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899282483) |
| [10 · 4d8c2e1d0](https://github.com/lcrmorin/scikit-learn/commit/4d8c2e1d05c92a6daca21129f1f85a8fbfbf2c70) | Match NumPy signed-curvature normalization | [18](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899579875), [20](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899613946), [23](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899744405) |
| [07 · 0724bfdd6](https://github.com/lcrmorin/scikit-learn/commit/0724bfdd6afe1ba2d46ae3ba1f8bfa8a64434b17) | Restore NumPy Fortran-order initialization | [22](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899735176) |
| [09 · 42103a772](https://github.com/lcrmorin/scikit-learn/commit/42103a772d8b1547283870743fec5ade867632da) | Skip unused NumPy device lookup | [19](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899589951) |
| [16 · e2c25795f](https://github.com/lcrmorin/scikit-learn/commit/e2c25795fa3b33ac35d7c3ff44856eb692d3509d) | Shorten identity lifetime and copy out the returned step | [4](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899110051), [6](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899161603), [32](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789656) |
| [12 · 954ceca30](https://github.com/lcrmorin/scikit-learn/commit/954ceca30207c6651e1cb9af4a5b22bbc9925b85) | Check host/device weights for Newton–Cholesky | [25](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899797377) |
| [13 · 6a90f5e6c](https://github.com/lcrmorin/scikit-learn/commit/6a90f5e6ce25910ce16e585d8934438f466f25c6) | Check step padding and zero-curvature handling | [12](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899401278), [14](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899484797), [15](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899492498) |
| [14 · 61d34338a](https://github.com/lcrmorin/scikit-learn/commit/61d34338ac46f8e5b064d5916a372481b6bbc6b9) | Add the missing CuPy float32 combination | [30](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4900004834) |
| [15 · 3cd6a7e52](https://github.com/lcrmorin/scikit-learn/commit/3cd6a7e5225d322f0015118903f2e4819e9cf62a) | Use the shared seed for direct derivative comparisons | [35](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789735) |

## 3. Deferred work

| Commit | Change | Review points |
|---|---|---|
| [17 · 5ea7baa30](https://github.com/lcrmorin/scikit-learn/commit/5ea7baa300035170e39938bfa1befd81f2cd6e80) | Normalize NumPy alpha/C scalars on non-NumPy backends | [16b](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899542654) |
| [18 · 2bdc77667](https://github.com/lcrmorin/scikit-learn/commit/2bdc77667393129d5fe11dedc09c21544f34b5f0) | Separate zero-column and duplicate-column recovery fixtures | [27](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899859119), [29](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899967629) |
| [19 · ad5ed433f](https://github.com/lcrmorin/scikit-learn/commit/ad5ed433f1fa99451517406a9f63e6dec450ddc4) | Shared seed for the deferred zero-column recovery fixture | [35](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789735) |

## 4. Separate performance proposals

| Commit | Change | Review points |
|---|---|---|
| [11 · 466dc3faa](https://github.com/lcrmorin/scikit-learn/commit/466dc3faa1bec9af7c58e2c3eaec7490d0f53f03) | Preallocate the multinomial Hessian and separate intercept terms | [21](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4899681416), [33](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789687), [34](https://github.com/scikit-learn/scikit-learn/pull/35535#discussion_r4905789711) |
| [20 · 36ed32618](https://github.com/lcrmorin/scikit-learn/commit/36ed32618cbe085c8ca73ded981baa444b98d9c7) | Block binary Hessians with a private 2 MiB target | Separate proposal |

## Validation and decisions still open

- [Validation record](validation.md): independent checks of the smaller set, assembled-branch checks, baseline reproductions and exact exclusions. Test counts are parametrized cases, not new functions.
- [Benchmark](benchmarks/README.md): 2 MiB was selected from CPU/Metal measurements; it is not universally fastest. Raw timings, environment and reconstruction provenance are included. Historical block-size measurements are not claimed as timings of this full reorganized branch.
- [Personal CI workflow](../../.github/workflows/newton-review.yml) runs CPU checks. Its separate standalone L-BFGS CV diagnostic is non-gating; its failures remain visible in uploaded results. No CUDA, MPS, XPU or dpnp-GPU coverage is implied by that workflow. See [runs](https://github.com/lcrmorin/scikit-learn/actions/workflows/newton-review.yml?query=branch%3Anewton-review-shareable-dec23).
- The condition-number rule is unchanged. The full inverse still has quadratic storage; commit 16 shortens temporary-buffer lifetimes but does not replace the algorithm or guarantee allocator-reserved memory is returned to the OS.
- Commit 10 matches the existing NumPy curvature normalization. It does not choose a new policy for negative-total-weight regularization.
- Discussion for deferred 17: `tol` could merit a separate scalar-compatibility check; no new `tol` failure is established here, and tolerance handling is unchanged. NumPy's existing scalar arithmetic is preserved.
- Original weighted-X/intercept prototype 12 remains available in the [old proposal](https://github.com/lcrmorin/scikit-learn/commit/a637a17ae8fd7c4085d1ef5e4dd02210a7dc2460) and is omitted here. The numbering above belongs to the revised lists.

## Building and checking

Use the repository's [development setup](../../doc/developers/development_setup.rst). In an environment with PyTorch, array-api-strict and the build/test dependencies installed:

```sh
python -m pip install --no-build-isolation -e .
python review_materials/newton-35535/run_checks.py -q sklearn/linear_model/_glm/tests/test_newton_solver.py sklearn/linear_model/tests/test_linear_loss.py sklearn/linear_model/tests/test_logistic.py -k 'not cuda and not xpu and not gpu and not mps and not (test_logistic_regression_cv_array_api_compliance and lbfgs)'
```

On an Apple Silicon Mac with Metal available, add `--metal` and select `-k mps` for the Metal matrix. The runner errors if Metal is unavailable and treats actual CPU-fallback warnings as errors. Remove the standalone L-BFGS CV exclusion to reproduce the broader diagnostic suite. Benchmark commands are in the linked study; they use synthetic data only.

This pull request includes code written with the assistance of AI. The code has not yet been reviewed by a human.
