# Cross-Entropy Loss: Loop and Vectorized Versions

- Date: 2026-12-01
- Time spent: 1 h 40 min
- Stage: Stage 0 / Week 2 / Session 3: `cross_entropy_loop`, `cross_entropy` + 17 tests
- Reading: [d2l 3.1.2.1 Maximum Likelihood](https://d2l.ai/chapter_linear-classification/softmax-regression.html#sec-softmax-regression-loss-func) (3.1.2.2 gradient and 3.1.2.3 entropy skipped) · [numpy.clip](https://numpy.org/doc/stable/reference/generated/numpy.clip.html) · [numpy.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html)
- Result: warm-up 2 right, 1 half; hand calculation right; all 53 tests pass. Self-check: 1 mostly right, 2 and 3 half. Weak spot: **telling apart the two zero-probability cases**, and naming the operation (not just the shape) when explaining.

## 1. Warm-up (session 2 review)

- `allclose(a, b)`: $|a - b| \le \text{atol} + \text{rtol} \cdot |b|$, defaults `atol = 1e-8`, `rtol = 1e-5`.
  - I wrote `<` and `b` without absolute value. It is `≤`, and `|b|`: without it, a negative `b` gives a negative tolerance and `allclose(-1.0, -1.0)` would fail.
- Not symmetric: only `|b|` is scaled, so `b` is the reference: `allclose(my_result, reference)`. ✓
- Row-wise softmax `shifted = x - row_max`: `(n, k)`. The size-1 axis of `row_max` `(n, 1)` is **stretched** to k. ✓ (wrong last session)
- Also renamed `max` -> `z_max` in `softmax_loop` (no more shadowing the built-in).

## 2. Reading: cross-entropy

- $\hat{y}_j = P(y = j \mid \mathbf{x})$: softmax output j is **interpreted as** the conditional probability of class j given input x.
- **One-hot vector**: length q, 1 at the true class, 0 elsewhere. Classes have no order, and it lines up element by element with $\hat{\mathbf{y}}$.
- Probability of the observed class, **one sample**, product over **classes** j:

$$P(y \mid \mathbf{x}) = \prod_{j=1}^{q} \hat{y}_j^{\,y_j} = \hat{y}_y$$

  Where $y_j = 0$, $\hat{y}_j^0 = 1$, so only the true-class term survives. Example: $0.21^0 \times 0.69^1 \times 0.10^0 = 0.69$.
- **n samples**, product over **samples** i; log turns the product into a sum (negative log-likelihood, NLL):

$$-\log \prod_{i=1}^{n} P(y^{(i)} \mid \mathbf{x}^{(i)}) = \sum_{i=1}^{n} l(\mathbf{y}^{(i)}, \hat{\mathbf{y}}^{(i)})$$

- Per-sample loss:

$$l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^{q} y_j \log \hat{y}_j = -\log \hat{y}_y$$

  `log` is the natural log (unit: nats). The book sums over samples; my function returns the **mean** (sum / n), so the loss size does not depend on batch size.
- Behaviour: $\hat{y}_y \to 1$: loss $\to 0$; $\hat{y}_y \to 0$: loss $\to \infty$ (**confident mistakes** are punished hardest). Loss depends only on the true-class probability; wrong classes matter only because each row sums to 1.

### Why write a sum if only one term survives?

1. It is the general definition between two distributions, $H(\mathbf{y}, \hat{\mathbf{y}})$. Non-one-hot labels use every term: ambiguous labels (70% shirt / 30% T-shirt), label smoothing, distillation.
2. The sum form vectorizes: `y * log(p)` + row sum, no "pick a different index per row".
3. In practice frameworks often do pick the one term: PyTorch `cross_entropy` takes class indices, which saves work when q is huge (e.g. vocabularies).

## 3. Hand calculation

`p = [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]`, `y = [[1, 0, 0], [0, 1, 0]]`

- $l^{(1)} = -\ln 0.7 \approx 0.35667$, $l^{(2)} = -\ln 0.3 \approx 1.20397$
- Mean: **0.78032387** (`CE_HAND` in the tests)
- Sample 2 is worse: only 0.3 on the true class.

| variable | shape |
| --- | --- |
| `p`, `y`, `safe_p`, `log(safe_p)`, `y * log(...)` | `(n, k)` |
| per-sample loss (`sum(axis=1)`) | `(n,)` |
| output (`mean()`) | `()` |

- I wrote the last one as `(1,)`: wrong. `mean()` without `axis` gives a **0-d scalar**, shape `()`. `(1,)` is a 1-D array with one element.

## 4. `len` and 0-d arrays

- `len(a)` = length of the **first axis** = `a.shape[0]`. A 2-D array is a sequence of rows, the same reason `for row in x` gives rows.
- `len(np.zeros((4, 3, 5)))` -> 4; `len(np.zeros(7))` -> 7; `len(np.array(3.0))` -> `TypeError: len() of unsized object`.
- For a 0-d array: `.shape` -> `()`, `.ndim` -> `0`, `.size` -> `1`. That is why tests check `np.ndim(out) == 0`, never `len`.

## 5. The `0 * log(0)` trap

```python
>>> 0 * np.log(0.0)
RuntimeWarning: divide by zero encountered in log
RuntimeWarning: invalid value encountered in scalar multiply
np.float64(nan)
```

- I predicted 0. Actually `np.log(0)` -> `-inf` (warning, no error; `math.log(0)` raises `ValueError`), then `0 * (-inf)` is undefined -> `nan`.
- "0 log 0 = 0" is a **convention** from information theory (limit of x log x); floating point does not know it.
- One `nan` poisons the row sum, then the mean: the **whole batch loss** becomes `nan`.
- Fix: clip **before** log, so log never sees 0: `0 * log(EPS) = 0 * (-27.6) = 0`.

| case | loop version | vectorized version |
| --- | --- | --- |
| p = 0, y = 0 (wrong class) | never takes this log: avoided by design | clip: `0 * log(EPS) = 0` |
| p = 0, y = 1 (true class) | `max(prob, EPS)` before `math.log` | clip: `-log(EPS) ≈ 27.6`, finite |

## 6. Implementation

```python
EPS = 1e-12  # shared by both versions
```

Loop version (different route: find the 1, take one log):

- `zip(p, y)` -> one row of each; inner `zip(p_row, y_row)` -> `(prob, label)` pairs.
- `if label == 1`: `safe_prob = max(prob, EPS)`, accumulate `-math.log(safe_prob)`.
- Return `total / count` (or `total / len(p)`, since `len(p)` is n).

Vectorized version: `np.clip(p, EPS, 1)` -> `np.log` -> `-... * y` -> `.sum(axis=1)` -> `.mean()`.

- `np.clip(a, a_min, a_max)` returns a **new** array; the input is not modified.
- No `keepdims` needed: after the row sum nothing is broadcast back against `(n, k)`.

## 7. Bugs I made (and what caught them)

| bug | symptom | caught by |
| --- | --- | --- |
| loop: only iterated `p`, started writing `p * ...` | stuck: no access to the label row | review (use `zip(p, y)`) |
| loop: `max(EPS, math.log(prob))`, clamped the **output** of log | every result `-1e-12`; `math domain error` when prob = 0 | `test_hand_example`, `test_zero_prob_on_true_class` |
| loop: `if EPS > -math.log(prob)` | same root cause, plus missing indentation | review |
| vectorized: `safe_p.log()` | `AttributeError: 'numpy.ndarray' object has no attribute 'log'` | all vectorized tests |
| names: `j` for a probability, `one_hot` for weighted log terms, `total` for per-sample losses | none (readability) | review |

Lesson: `EPS` protects the **input** of log. Order is "fix the probability, then take the log".

### NumPy: function form vs method form

| operation | function | method |
| --- | --- | --- |
| sum / max / mean | `np.sum(a)` | `a.sum()` ✓ |
| clip | `np.clip(a, lo, hi)` | `a.clip(lo, hi)` ✓ |
| log / exp / sqrt | `np.log(a)` | **none** ✗ |

Rule of thumb: reductions have methods; element-wise math functions are `np.xxx(a)` only.

## 8. Self-check (oral)

1. Why clip before log? Mostly right. Precise version: `log(0) = -inf`, `0 * -inf = nan`, and `nan` spreads through the sum and the mean, so the whole loss is `nan`. `EPS` must act on the input of log.
2. Why does the loop version avoid `0 * log(0)`? Half: I said "because of `EPS`". Actually it **only takes the log where label == 1**, so y = 0 positions are never touched. `EPS` handles the other case (true-class probability 0).
3. Which two reductions take `(n, k)` to `()`? Half: I gave only the shapes. Answer with the operation **and** the axis removed: `sum(axis=1)` removes k -> `(n,)`; `mean()` removes n -> `()`.

## 9. Mistakes to watch in session 4

- [ ] Fix the input before an unsafe operation (log, sqrt), not the output after it.
- [ ] Reductions shrink axes; a full reduction gives `()`, not `(1,)`.
- [ ] Element-wise math is `np.xxx(a)`, not `a.xxx()`.
- [ ] When explaining, name the operation and the axis, not just the shape.
- [ ] Distance matrix: formula B can give tiny negative numbers from rounding; handle them **before** `sqrt` (same idea as clip before log).

## 10. Vocabulary

| Term | Meaning |
| --- | --- |
| discrepancy | 差异、不一致（本应相符却对不上） |
| interpret ... as ... | 把……理解为、看作 |
| conditional probability | 条件概率 |
| one-hot vector | 独热向量 |
| independent | 独立的 |
| negative log-likelihood (NLL) | 负对数似然 |
| per-example loss | 每个样本的损失 |
| objective | 目标函数 |
| diverge to infinity | 发散到无穷大 |
| penalize | 惩罚 |
| confident mistake | 自信的错误（很笃定却猜错） |
| nats | 奈特（用自然对数时信息量的单位） |
| unsized object | 没有大小（长度）的对象 |

## 11. Next steps

- Commit: `week2: cross-entropy loop and vectorized versions with tests (2026-12-01)`
- Session 4 (12-02): distance matrix. First 5 minutes, without notes: why clip comes before log, what `0 * np.log(0.0)` returns, and the shape of `len(np.zeros((4, 3, 5)))`.
