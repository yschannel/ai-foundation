# Softmax Implementation: 1-D, Row-wise, Loop Versions

- Date: 2026-11-30
- Time spent: 1.5 h (done in parallel with another task)
- Stage: Stage 0 / Week 2 / Session 2: `softmax`, `softmax_loop`, `softmax_rows`, `softmax_rows_loop` + 36 tests
- Reading: [numpy.max](https://numpy.org/doc/stable/reference/generated/numpy.max.html) · [numpy.allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html)
- Result: warm-up 4 right, 1 half; predictions 5 right, 1 half; all 36 tests pass. Weak spot: **writing intermediate shapes correctly** and keeping the loop version truly independent.

## 1. Warm-up (session 1 review)

- `np.exp(1000.0)` -> `inf` + `RuntimeWarning: overflow encountered in exp`.
- `np.exp(-1000.0)` -> `0.0`, **no warning** (underflow is silent).
- Direct formula on `[1000, 1001, 1002]` -> inf / inf -> `[nan, nan, nan]`.
- Subtract the max -> `[0.090, 0.245, 0.665]`. Two reasons I missed:
  1. result unchanged (shift invariance), this is what makes the trick legal;
  2. the largest term becomes exp(0) = 1, so the denominator >= 1.
- `softmax([5, 5 + ln 2])` = `[1/3, 2/3]` ✓ (wrong last time).

## 2. `np.max`: axis and keepdims

- `axis=None` (default): operates on the **flattened input** (all elements as one 1-D array) -> one scalar. This is the "global max" bug in row-wise softmax.

```python
x = np.array([[1., 5., 2.],
              [7., 0., 3.]])          # (2, 3)
x.max()                               # 7.0, scalar
x.max(axis=1)                         # [5., 7.], (2,)
x.max(axis=1, keepdims=True)          # [[5.], [7.]], (2, 1)
x - x.max(axis=1, keepdims=True)      # [[-4, 0, -3], [0, -7, -4]]
x - x.max(axis=1)                     # error: (2, 3) vs (2,), 3 vs 2
```

- Square case: `y` `(3, 3)`, `y - y.max(axis=1)` -> **no error**. `(3,)` is treated as one row and copied to every row, so it subtracts **per column**. Shapes match by accident, NumPy cannot warn.
- The error is a **shape** mismatch, not a **type** (dtype) mismatch. Keep the two words apart.

## 3. `np.allclose`

$$|a - b| \le \text{atol} + \text{rtol} \cdot |b|$$

- Element-wise check, then `.all()` -> **one** `True`/`False`. `np.isclose` returns the element-wise boolean array.
- Defaults: `rtol = 1e-5`, `atol = 1e-8`.
- Large numbers: the `rtol * |b|` part dominates (tolerance scales with size). Small numbers: only `atol` is left.
- **Pitfall**: for magnitudes much smaller than 1, the default `atol` is too loose. `allclose(1e-8, 1e-9)` is `True` although they differ 10x.
- **Not symmetric**: only `|b|` is scaled, so `b` is the reference. Convention in tests: `allclose(my_result, reference)`.
  - `allclose(1.0, 1.00001001)` -> True, `allclose(1.00001001, 1.0)` -> False.
- `nan` never equals anything (even itself), so by default any `nan` -> False. `equal_nan=True` treats `nan` in the same position as equal.
- `allclose` **broadcasts** before comparing: `allclose(x.max(axis=1, keepdims=True), [5., 7.])` compares `(2, 1)` with `(2,)` as a `(2, 2)` grid -> False here, but it never checks shapes. So tests check `out.shape` separately first.
- Why not `==`: floating-point rounding, e.g. `0.1 + 0.2 == 0.3` is False.

Worked example: `allclose([1e10, 1e-7], [1.00001e10, 1e-8])`

| pair | \|a − b\| | allowed | ok? |
| --- | --- | --- | --- |
| 1e10, 1.00001e10 | 1e5 | ≈ 1.00001e5 | ✓ |
| 1e-7, 1e-8 | 9e-8 | ≈ 1e-8 | ✗ |

-> `False`.

## 4. Implementation

Shapes for row-wise softmax, `x` `(n, k)`:

| variable | shape | note |
| --- | --- | --- |
| `x` | `(n, k)` | |
| `row_max` | `(n, 1)` | reduction + `keepdims=True` |
| `shifted` | `(n, k)` | broadcasting keeps the full shape (I wrote `(n, 1)`: wrong) |
| `e` | `(n, k)` | element-wise |
| `row_sum` | `(n, 1)` | reduction + `keepdims=True` |
| `out` | `(n, k)` | |

Rule: **only reductions (`max`, `sum`) shrink an axis**. Element-wise ops and broadcasting keep the full shape.

Loop versions:

- `softmax_loop`: plain `for` loops + `math.exp`, still subtract the max (`math.exp(1000)` raises `OverflowError`, it does not return `inf`). Return `np.array(result)`, not a list.
- `softmax_rows_loop`: `for row in x` gives each row, shape `(k,)` -> call the 1-D `softmax(row)` -> collect -> `np.array(rows)` stacks n `(k,)` into `(n, k)`.
- A loop version must use a **different route** from the vectorized one. If both are vectorized, the same mistake (e.g. wrong axis) can appear in both, and the comparison proves nothing.

## 5. Bugs I made (and what caught them)

| bug | symptom | caught by |
| --- | --- | --- |
| renamed to `shifted = z - z_max` but kept `np.exp(z - shifted)` -> `z - (z - z_max) = z_max` | every probability equal (1/3, 1/7) | `test_hand_example`, random comparison |
| `softmax_loop` returned a list | `'list' object has no attribute 'shape'` | `test_shape_is_1d` |
| `softmax_rows_loop` used `axis=0` (column-wise) and no loop | rows sum to 1.119, 1.881 | `test_each_row_sums_to_one` |
| shape comment `shifted (n, 1)` | none (comment only) | review |
| `raise` left after `return` (twice); variable named `max` shadows built-in | none | review |

Lesson: after **any** change, even a rename, rerun the tests.

## 6. Python `for` loops (vs C)

```python
for v in z:                    # iterate over elements directly
for i in range(len(z)):        # 0 .. n-1, like for (i = 0; i < n; i++)
for i, v in enumerate(z):      # index and value
for row in x:                  # 2-D array: one row (k,) per step
```

- Colon `:` + indentation, no braces. No need to declare the loop variable first.
- Patterns: accumulate (`total += ...`), collect (`result = []` + `result.append(...)`), running max (`if v > z_max: z_max = v`).

## 7. Mistakes to watch in session 3

- [ ] Write every intermediate shape before coding, and remember broadcasting keeps the full shape.
- [ ] Shape mismatch ≠ type mismatch.
- [ ] Missing `keepdims`: n ≠ k -> error; n = k -> silently wrong (oral check in session 5).
- [ ] Loop version = different route, not another vectorized version.
- [ ] Cross-entropy will take `log` of softmax output, which can be exactly 0 -> `log(0) = -inf`.

## 8. Vocabulary

| Term | Meaning |
| --- | --- |
| flatten / flattened input | 展平 / 展平后的输入 |
| element-wise equal | 逐元素相等 |
| within a tolerance | 在容差范围内 |
| tolerance | 容差 |
| relative / absolute tolerance | 相对容差 / 绝对容差 |
| magnitude | 大小、量级（绝对值） |
| order of magnitude | 数量级 |
| symmetric in a and b | 对 a 和 b 对称 |
| NaN's | NaN 的复数写法 |
| reference value | 参考值 |
| shadow (a built-in) | （变量名）覆盖内置函数 |

## 9. Next steps

- Commit: `week2: softmax 1-D and row-wise with loop versions and tests (2026-11-30)`
- Session 3 (12-01): cross-entropy. First 5 minutes, without notes: the `allclose` formula, why it is not symmetric, and the shape of `shifted` in row-wise softmax.
