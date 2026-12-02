# Distance Matrix (Part 1): Broadcasting Version and Loop Version

- Date: 2026-12-02 (study day; ran past midnight)
- Time spent: 1.5 h
- Stage: Stage 0 / Week 2 / Session 4a: `dist_matrix` (formula A), `dist_matrix_loop` + 15 tests
- Reading: [numpy.matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) (2-D part, 1-D promotion rules) · broadcasting rules reviewed from the 11-26 note, not re-read
- Result: warm-up 2 right, 1 mostly right; hand calculation right; all 15 distance tests pass. Weak spot: **which index each broadcast copy depends on** (`diff[i, j]` order), and reaching for `@` when a per-cell operation is needed.
- Not done (moved to next session): formula B (expanded form with `X @ X.T`).

## 1. Warm-up (session 3 review)

1. Clip before log: right idea. Precise: `log(0)` is **`-inf`** (keep the sign). The `nan` comes from `0 * (-inf)` at y = 0 positions, then spreads through `sum(axis=1)` and `mean()`. Fixing the output of log is too late; `EPS` protects the input.
2. `0 * np.log(0.0)`: `np.log(0.0)` -> `-inf` (RuntimeWarning, no exception; `math.log(0)` raises `ValueError`), then `0 * (-inf)` is undefined -> `nan`. ✓
3. `len(np.zeros((4, 3, 5)))` -> 4 ✓. `len(np.array(3.0))` -> `TypeError: len() of unsized object`: a 0-d array has shape `()`, so there is no axis 0. ✓

## 2. `matmul` / `@`

- `matmul` = **mat**rix **mul**tiplication. `a @ b` is the same as `np.matmul(a, b)`.
- Shape rule: `(n, k) @ (k, m) -> (n, m)`. The shared k disappears. If the last dim of `x1` differs from the second-to-last dim of `x2`: `ValueError`.
- `@` vs `*`:

| | `a @ b` | `a * b` |
| --- | --- | --- |
| meaning | matrix product (row · column) | element-wise product |
| `(3, 4)` with `(3, 4)` | `ValueError` (4 vs 3) | `(3, 4)` |

- N-D (N > 2): treated as a **stack of matrices** in the last two axes; the leading axes broadcast. `(5, 3, 4) @ (5, 4, 2) -> (5, 3, 2)`. (Needed later for batches / attention.)
- 1-D arguments are promoted, then the added 1 is removed:

| case | promote | multiply | result |
| --- | --- | --- | --- |
| `v @ M`, v `(k,)` first | prepend 1: `(1, k)` (row vector) | `(1, k) @ (k, m) -> (1, m)` | `(m,)` |
| `M @ v`, v `(k,)` second | append 1: `(k, 1)` (column vector) | `(n, k) @ (k, 1) -> (n, 1)` | `(n,)` |

### `X.T` and `X @ X.T`

- `X.T` = transpose: rows become columns, `(n, d) -> (d, n)`. An attribute (no parentheses), returns a view (no copy).
- `X @ X.T`: `(n, d) @ (d, n) -> (n, n)`.
  - `[i, j]` = row i of `X` · column j of `X.T` = row i · row j = $\mathbf{x}_i \cdot \mathbf{x}_j$ (dot product of points i and j).
  - Diagonal `[i, i]` = $\mathbf{x}_i \cdot \mathbf{x}_i = \lVert \mathbf{x}_i \rVert^2$ (squared length). Used by formula B.

## 3. Distance matrix: definition and hand calculation

- `X` `(n, d)`: each row is a point. `D[i, j]` = Euclidean distance between point i and point j. Output `(n, n)`.

`X = [[0, 0], [3, 4], [1, 1]]`

$$D = \begin{bmatrix} 0 & 5 & \sqrt{2} \\ 5 & 0 & \sqrt{13} \\ \sqrt{2} & \sqrt{13} & 0 \end{bmatrix}$$

- Diagonal is 0: distance from a point to itself. ✓
- Symmetric: I said "distance between two points is fixed". Precise reason: $\mathbf{a} - \mathbf{b} = -(\mathbf{b} - \mathbf{a})$, and squaring removes the sign, so $\lVert \mathbf{a} - \mathbf{b} \rVert = \lVert \mathbf{b} - \mathbf{a} \rVert$.

## 4. The difference table `diff`

`diff = X[:, None, :] - X[None, :, :]` is an **n × n table whose cells are vectors** (like a multiplication table): row header `X[i]`, column header `X[j]`, cell = `X[i] - X[j]`. Shape `(n, n, d)`: first two axes = which cell, last axis = the vector inside it.

| array | shape | `[i, j, :]` | why |
| --- | --- | --- | --- |
| `A = X[:, None, :]` | `(n, 1, d)` | `X[i]` | axis 1 has length 1 and is stretched: **does not depend on j** |
| `B = X[None, :, :]` | `(1, n, d)` | `X[j]` | axis 0 has length 1 and is stretched: **does not depend on i** |
| `diff = A - B` | `(n, n, d)` | `X[i] - X[j]` | |

Rule: **wherever `None` is inserted, that index has no effect.**

Broadcast check (n = 3, d = 2):

| axis | A `(3, 1, 2)` | B `(1, 3, 2)` | result |
| --- | --- | --- | --- |
| 0 | 3 | 1 -> stretched to 3 | 3 |
| 1 | 1 -> stretched to 3 | 3 | 3 |
| 2 | 2 | 2, equal | 2 |

`diff` for the 3 points:

| | col 0 | col 1 | col 2 |
| --- | --- | --- | --- |
| row 0 | [0,0] | [-3,-4] | [-1,-1] |
| row 1 | [3,4] | [0,0] | [2,3] |
| row 2 | [1,1] | [-2,-3] | [0,0] |

- I first said `diff[1, 2] = X[j] - X[i] = [3, 4]`: wrong order and wrong value. Correct: `X[1] - X[2] = [2, 3]`, and $2^2 + 3^2 = 13$ matches $D[1,2] = \sqrt{13}$.
- `diff[2, 0] = X[2] - X[0] = [1, 1]` ✓

## 5. From `diff` to `D` (formula A)

| step | operation | axis | shape |
| --- | --- | --- | --- |
| `diff` | | | `(n, n, d)` |
| `sq = diff ** 2` | element-wise square | none | `(n, n, d)` |
| `sq_dist = sq.sum(axis=2)` | sum, removes d | `axis=2` (or `-1`) | `(n, n)` |
| `out = np.sqrt(sq_dist)` | element-wise sqrt | none | `(n, n)` |

- I first proposed "do a matmul on the axis": wrong. `diff @ diff` multiplies the last two axes `(3, 2) @ (3, 2)` -> `ValueError`. `@` combines **different** rows and columns (all pairs); here each cell only needs its **own** dot product: square + sum.
- Say `axis=2`, not "the second axis" (ambiguous between counting from 0 and from 1).

## 6. Implementation

Formula A (no loops): `X[:, None, :] - X[None, :, :]` -> `** 2` -> `.sum(axis=2)` -> `np.sqrt`.

Loop version (scalars only: `X[i, k]`, `math.sqrt`, output from `np.zeros((n, n))`; no `X[i] - X[j]`, which is already a vector operation):

- Three loops: i, j over points, k over coordinates.
- `sq_sum = 0.0` is reset **inside the j loop, outside the k loop**, so every pair (i, j) starts from 0.

Tests: shape, hand example, zero diagonal + symmetric, non-negative, single point, d = 1, input not modified, random comparison with the loop version. **15 passed.**

## 7. Mistakes (and fixes)

| mistake | fix |
| --- | --- |
| `log(0)` written as `inf` | it is `-inf` |
| `diff[i, j]` = `X[j] - X[i]` | `X[i] - X[j]`; `None` position = ignored index |
| symmetry "because distance is fixed" | `a - b = -(b - a)`, squaring removes the sign |
| `@` to get each cell's length | element-wise square + `sum(axis=2)` |
| `b.sqrt()` | `np.sqrt(b)`: element-wise math has no method form (same as `log` last session) |
| `asix=2` | typo: `axis` |
| `sq_dist = np.sqrt(...)` | name says squared distance but holds distance; split into `sq_dist` and `out` |
| loop: `add = 0` | `sq_sum = 0.0`: name says what it holds, float like before |

## 8. Next session (formula B)

- Expand $\lVert \mathbf{a} - \mathbf{b} \rVert^2 = (\mathbf{a} - \mathbf{b}) \cdot (\mathbf{a} - \mathbf{b})$ into $\lVert \mathbf{a} \rVert^2$, $\lVert \mathbf{b} \rVert^2$, $\mathbf{a} \cdot \mathbf{b}$.
- Which expression gives all $\mathbf{x}_i \cdot \mathbf{x}_j$ at once? How to get `sq_norm` `(n,)` without `@`?
- $\lVert \mathbf{x}_i \rVert^2$ varies with the row, $\lVert \mathbf{x}_j \rVert^2$ with the column: `(n, 1)` or `(1, n)`?
- Hand check with the 3 points: `sq_dist[1, 2]` should be 13.
- Tiny negative values from rounding: handle them **before** `sqrt`.

## 9. Vocabulary

| Term | Meaning |
| --- | --- |
| Euclidean distance | 欧氏距离 |
| distance matrix | 距离矩阵 |
| matrix multiplication (matmul) | 矩阵乘法 |
| element-wise | 逐元素的 |
| transpose | 转置 |
| signature | （函数的）签名；这里指输入输出 shape 的模式 |
| conventional | 常规的 |
| stack of matrices | 一摞矩阵 |
| reside in | 位于、"住在" |
| promote ... to ... | 把……提升成…… |
| prepend / append | 在前面加 / 在后面加 |
| freshly-allocated | 新分配（内存）的 |
| symmetric | 对称的 |
| view | 视图（不复制数据的数组） |
