# Timing + Oral Self-Check (Week 2 Wrap-up)

- Date: 2026-12-03
- Time spent: TBD
- Stage: Stage 0 / Week 2 / Session 5: `bench.py` (loop vs vectorized timing), memory estimate, oral self-check
- Result: self-check 3/3 after hints; `best_time` right on the first try; predictions 1/3 right (B faster ✓; speedup and memory ✗). **Week 2 done.**
- Key lesson: the speedup depends on **how many times the Python loop runs**, not on "loop vs no loop".

## 1. Oral self-check

1. **Shift invariance.** Subtracting c multiplies numerator and denominator by the same factor exp(−c), which cancels. Any c works; the max is chosen so every exponent is ≤ 0 and `exp` cannot overflow. ✓
2. **Distance-matrix shapes.**
   - A: `X (n, d)` -> `(n, 1, d)` and `(1, n, d)` -> `diff (n, n, d)` -> square -> `sum(axis=2)` -> `(n, n)` -> `sqrt`.
   - B: `gram = X @ X.T (n, n)`; `sq_norm (n,)`; `sq_norm[:, None] (n, 1)` + `sq_norm[None, :] (1, n)` -> `(n, n)`; minus `2 * gram`. ✓ (needed a nudge: two `None`s, one per direction)
3. **Row softmax without `keepdims`.** The *output* is `(n, k)`, same as the input; `(n, 1)` is only the shape of the per-row max / sum. (I mixed these up at first.) Without `keepdims`, `m` is `(n,)` and broadcasting aligns from the **right**, so `(n,)` acts like `(1, n)`:
   - `x (3, 4)`, `m (3,)`: last axis 4 vs 3 -> **error**.
   - `x (4, 4)`, `m (4,)`: no error; `x[i, j]` subtracts the max of **row j** -> **silent bug**. Not shift invariance: within one row, each element subtracts a *different* constant. Shapes look fine, so only multi-row tests with different scales catch it.

## 2. `best_time`

```python
def best_time(fn, x, repeat=REPEAT):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(x)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return min(times)
```

- `perf_counter()` alone means nothing; only the **difference** of two calls is elapsed time.
- Take the **minimum**: other programs can only make a run slower, never faster.
- Pass the function itself, no parentheses: `best_time(dist_matrix_loop, X)` (like a C function pointer).
- Bug I hit: `best_time(softmax_rows_loop)` -> `TypeError: missing 1 required positional argument: 'x'`.

## 3. Results (best of 5)

Distance matrix, d = 8

| n | loop (s) | A bcast (s) | B matmul (s) | loop/A | loop/B |
| --- | --- | --- | --- | --- | --- |
| 100 | 0.02770 | 0.00070 | 0.00005 | 39.5 | 573.6 |
| 1000 | 3.12165 | 0.09453 | 0.01824 | 33.0 | 171.2 |

Row softmax, k = 10

| n | loop (s) | vec (s) | loop/vec |
| --- | --- | --- | --- |
| 100 | 0.00080 | 0.00003 | 24.4 |
| 1000 | 0.00379 | 0.00013 | 28.9 |
| 10000 | 0.04254 | 0.00267 | 15.9 |

Memory, n = 1000, d = 8: A's `diff` ~ 64 MB, B's `gram` ~ 8 MB.

| prediction | mine | actual |
| --- | --- | --- |
| loop / A at n = 1000 | ~1000x | ~33-45x ✗ |
| faster of A, B | B | B, ~4x ✓ |
| A's array | 8 MB | 64 MB ✗ (1000 × 1000 × 8 elements × 8 bytes; 8 MB is B's size) |

## 4. Why

- **Why vectorized is faster.** Each Python iteration does overhead work: interpret the line, box `X[i, k]` into a Python object, check its type, build a new object for the result. The loop version does this n·n·d = 8 million times (~0.4 µs each). NumPy runs the same loop in compiled C: types fixed once (all float64), contiguous memory, overhead paid **once per call**. Same reason C loops are fast.
- **Why A is "only" ~40x faster.** No Python loop, but it builds several 64 MB `(n, n, d)` temporaries (`diff`, `sq`); much time goes to moving memory.
- **Why B is fastest.** Biggest array is `(n, n)`, and `X @ X.T` goes to an optimized matrix-multiply library.
- **Why softmax gains less.** `softmax_rows_loop` loops only **n** times, and each call to `softmax(row)` is already vectorized. Less overhead to remove -> smaller speedup. If the inner `exp` / sum were Python loops too, the ratio would **grow** (more iterations, more overhead).

## 5. Large n (n = 20000, d = 8)

- A's `(n, n, d)`: 3.2 billion elements × 8 bytes ≈ **25.6 GB** -> likely `MemoryError`, not just slow.
- B is the choice, but `(n, n)` is still ~3.2 GB. Real fix: compute in **blocks** of rows (just know it exists).
- B's cost: **rounding error** near distance 0 (cancellation + `sqrt`), not "converging". *Converge* is for iterative algorithms (week 5).

## 6. Mistakes (and fixes)

| mistake | fix |
| --- | --- |
| predicted ~1000x speedup | A pays memory traffic; measure before believing |
| memory 8 MB | count every axis: n × n × d elements, then × 8 bytes |
| "row softmax output is `(n, 1)`" | output `(n, k)`; `(n, 1)` is the per-row max / sum |
| forgot `x` in `best_time(softmax_rows_loop)` | pass both: `best_time(fn, x)` |
| "converges near 0" | "rounding error near 0" |

## 7. Vocabulary

| Term | Meaning |
| --- | --- |
| benchmark | 基准测试（计时比较） |
| wall-clock time | 实际经过的时间 |
| overhead | 额外开销 |
| interpreter | 解释器 |
| compiled | 编译好的 |
| temporary (array) | 临时数组 |
| memory traffic | 内存读写量 |
| blocking / chunking | 分块计算 |
| converge | 收敛（迭代算法逐渐逼近某个值） |
