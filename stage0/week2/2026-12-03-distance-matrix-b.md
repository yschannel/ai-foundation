# Distance Matrix (Part 2): Expanded-Formula Version (Formula B)

- Date: 2026-12-03
- Time spent: 30 min
- Stage: Stage 0 / Week 2 / Session 4b: `dist_matrix_expanded` (formula B) + 2 new tests
- Result: warm-up 3/3; mapping questions 3/5 right (wrong: `sq_norm` function name, `EPS` vs clipping); implementation right on the first try. **77 passed.**
- Key lesson: formula B is correct but **not exact near distance 0** (cancellation + `sqrt`).

## 1. Warm-up (session 4a review)

1. `diff[i, j] = X[i] - X[j]`. Where `None` is inserted, that axis has length 1 and is stretched, so **the value does not depend on that index**. ✓ (spelling: *stretch*)
2. Per-cell length: square + `sum(axis=2)`, not `@`. Why: each cell needs only **its own** dot product; `@` combines **different** rows and columns (`diff @ diff` -> `(3, 2) @ (3, 2)` -> `ValueError`). ✓ (I forgot the "why" at first)
3. `b.sqrt()` fails: reductions have method forms (`b.sum()`, `b.max()`, `b.mean()`); element-wise math does not (`np.sqrt`, `np.log`, `np.exp`). ✓

## 2. Formula B

$$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2\,\mathbf{a} \cdot \mathbf{b}$$

| variable | code | shape | meaning |
| --- | --- | --- | --- |
| `gram` | `X @ X.T` | `(n, n)` | `[i, j]` = $\mathbf{x}_i \cdot \mathbf{x}_j$ (all pairs at once) |
| `sq_norm` | `(X * X).sum(axis=1)` | `(n,)` | $\lVert \mathbf{x}_i \rVert^2$ (own row only, no `@`) |
| `row_term` | `sq_norm[:, None]` | `(n, 1)` | varies with i |
| `col_term` | `sq_norm[None, :]` | `(1, n)` | varies with j |
| `sq_dist` | `row_term + col_term - 2 * gram` | `(n, n)` | broadcast to `(n, n)` |
| `out` | `np.sqrt(np.maximum(sq_dist, 0))` | `(n, n)` | clip tiny negatives first |

- In `X` `(n, d)` the d axis is `axis=1`; in formula A's `diff` `(n, n, d)` it was `axis=2`.
- There is no `np.sq_norm`. `np.linalg.norm` gives the norm (with sqrt), not the square.
- Hand check, points 1 `(3, 4)` and 2 `(1, 1)`: 25 + 2 − 2·7 = 13 ✓
- `@` is right here (all pairs), wrong in formula A (own cell only).

## 3. Tiny negatives: clip, not `EPS`

- `EPS` is a lower bound for the **input of log** (avoid 0). Here the problem is `sq_dist ≈ -1e-15`; adding 1e-12 may stay negative, and the diagonal would become `sqrt(1e-12) = 1e-6`, not 0.
- Fix: `np.maximum(sq_dist, 0)` or `np.clip(sq_dist, 0, None)`.
- `np.maximum(a, b)`: element-wise larger of two arrays. `np.max(a)`: reduction.

## 4. Precision: why the first test run failed

The code was right; the test tolerance was too strict. Max errors vs formula A:

| case | max error | where |
| --- | --- | --- |
| random (7, 3) | 8.4e-08 | `[1, 1]` diagonal |
| random (50, 8) | 2.4e-07 | `[25, 25]` diagonal |
| coordinates ~1e4, duplicated points | 4.9e-04 | `[16, 16]` diagonal |

- On the diagonal, ‖x‖² + ‖x‖² − 2x·x should be 0 but rounds to ~1e-15 (**cancellation**: subtracting big, nearly equal numbers).
- `sqrt` amplifies near 0: √(1e-15) ≈ 3e-8 > default `atol` 1e-8.
- Coordinates ~1e4 -> squares ~5e8 -> rounding ~1e-7 -> after sqrt ~5e-4.
- Formula A subtracts first: `X[i] - X[i]` is exactly 0. No such problem.
- Tests now use `atol=1e-6` (random) and `atol=1e-2` (large coordinates), with comments.

### `np.fill_diagonal(out, 0)`

- Modifies **in place**, returns `None`: write `np.fill_diagonal(out, 0)`, never `out = np.fill_diagonal(...)` (like `list.sort()` vs `sorted()`). Safe here because `out` is new, not the input.
- Only fixes i = j. Duplicate points with different indices (e.g. `D[0, 20]` after `np.vstack([base, base])`) are **off the diagonal** and keep the error. A cosmetic fix, not a cure.

### Trade-off and a trick

- Formula A: exact for small distances, but builds `(n, n, d)`.
- Formula B: only `(n, n)` arrays, uses fast matmul, but loses precision when points are close.
- Trick (know it): centering `Xc = X - X.mean(axis=0)` keeps all distances (translation invariance) but shrinks the numbers, so less cancellation. Same idea as subtracting the max in softmax.

## 5. Mistakes (and fixes)

| mistake | fix |
| --- | --- |
| `np.sq_norm(X)` | no such function: `(X * X).sum(axis=1)` |
| `EPS` before `sqrt` | clip to 0: `np.maximum(sq_dist, 0)` |
| "stretch" spelled *strench* | *stretch* |

## 6. Next session (5)

- Time loop vs formula A vs formula B with `time.perf_counter()` (n = 100, 1000); best of several runs.
- Which formula uses less memory? Estimate the `(n, n, d)` array size.
- Oral self-check (no notes): softmax shift invariance; distance-matrix shapes; row softmax without `keepdims`: error or silent bug?

## 7. Vocabulary

| Term | Meaning |
| --- | --- |
| expanded form | 展开式 |
| Gram matrix | 格拉姆矩阵（所有点积组成的矩阵） |
| squared norm | 范数的平方（长度的平方） |
| cancellation (catastrophic cancellation) | （灾难性）相消：相近的大数相减导致精度丢失 |
| rounding error | 舍入误差 |
| tolerance (`atol`, `rtol`) | 容差（绝对 / 相对） |
| in place | 原地（直接修改，不返回新数组） |
| translation invariance | 平移不变性 |
| clip | 截断（把超出范围的值压到边界） |
