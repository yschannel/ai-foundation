# Logistic Regression: Deriving the Cross-Entropy Gradient

- Date: 2026-12-09
- Time spent: 1 h 10 min
- Stage: Stage 0 / Week 3 / Session 3: what logistic regression is, why it uses cross-entropy instead of MSE, derive `∇L = (1/n) * X^T (σ(Xw) - y)` with shapes, hand-check a small example, compare with MSE
- Handwritten work: `derivations/2026-12-09-logistic-gradient.jpg` (small example, element-wise vs matrix formula)
- Result: warm-up H1 ✓, H2 reason wrong; `∂ℓ/∂p` wrong on the first try, right after splitting into two terms; `∂ℓ/∂z = p - y` ✓; final gradient ✓ (one shape mistake, and the X^T reason given as "shapes" again); small example fully right.
- Key lesson: **with cross-entropy, the σ' term cancels**, so the gradient at the score z is just `p - y` (prediction − truth), exactly like linear regression.

## 1. Warm-up

- H1 ✓: `∇L = (2/n) * X^T r`; `X (n, d)`, `w (d,)`, `y (n,)`, `r (n,)`, gradient `(d,)`.
- H2 ✗: I said X^T is used "so the result looks nice". Wrong. Without the transpose the product does not even exist (`(n, d) @ (n,)` fails when n != d).
  **The real reason**: gradient entry j = `Σ_i X_ij r_i` = column j of X · r. A matrix-vector product dots the *rows* of the matrix, so the column has to become a row: transpose.
  Shapes matching is a **check**, not the **reason**. (Second time today I gave shapes as the reason — see §9.)

## 2. What is logistic regression? (vs linear regression)

| | Linear regression | Logistic regression |
| --- | --- | --- |
| Question | "How much is this house worth?" | "Will this house sell within a month?" |
| Output | a number, any real | a probability in (0, 1) |
| Label y | real | 0 or 1 |
| Model | `ŷ = x·w` | `z = x·w`, then `p = σ(z)` |
| Loss | MSE | cross-entropy |

Despite the name, logistic regression is a **classification** model. It is linear regression plus one extra step, σ, which squashes the score into (0, 1). A straight line would go above 1 and below 0, which makes no sense as a probability.

![Linear vs logistic regression](figures/linear-vs-logistic.png)

Cross-entropy for one sample, `ℓ = -[y log p + (1 - y) log(1 - p)]`: since y is 0 or 1, only one term is active.
- y = 1: `ℓ = -log p` (p → 0 means ℓ → ∞)
- y = 0: `ℓ = -log(1 - p)`

So a model that is **confident and wrong is punished hard**. This is Week 2's cross-entropy with K = 2.

Deep-learning view: logistic regression = **a neural network with one neuron** (linear layer + activation). Classification networks end with "linear layer + sigmoid/softmax + cross-entropy", so today's gradient is the **first step of backprop** in every classifier.

## 3. Why not MSE on top of σ? (the part I didn't get at first)

Gradient = **slope of the loss**; a big slope = a big step in `w <- w - lr * grad`; a flat loss means "can't learn".

For one sample with y = 1, the chain rule z → p → ℓ gives `∂ℓ/∂z = (∂ℓ/∂p) * σ'(z)`, with `σ'(z) = p(1 - p)`:

- **MSE** `ℓ = (p - 1)^2`: `∂ℓ/∂p = 2(p - 1)` is **bounded** (about −2 at most), so `∂ℓ/∂z = 2(p - 1) * p(1 - p)`.
- **Cross-entropy** `ℓ = -log p`: `∂ℓ/∂p = -1/p` **grows** as p → 0, so `∂ℓ/∂z = (-1/p) * p(1 - p) = -(1 - p)`. The p cancels.

![MSE vs cross-entropy after a sigmoid](figures/mse-vs-ce-sigmoid.png)

| z | p | σ'(z) | MSE ∂ℓ/∂z | CE ∂ℓ/∂z |
| --- | --- | --- | --- | --- |
| 2 (right) | 0.88 | 0.105 | −0.025 | −0.12 |
| 0 (50/50) | 0.5 | 0.25 | −0.25 | −0.5 |
| −2 (wrong) | 0.12 | 0.105 | −0.185 | −0.88 |
| −10 (very wrong) | 0.00005 | 0.00005 | **−0.00009** | **−1.0** |

- MSE: since p ≥ 0, `(p - 1)^2 <= 1`. The punishment is **capped**, the curve goes flat on the left, and the model is stuck exactly when it is most wrong.
- Cross-entropy: `-log p → ∞`, the slope stays about −1, so it pushes hardest when most wrong.

My answer to "why is the MSE gradient ≈ 0 at z = −5?" was "because σ makes the slope tiny on the left" — half right. The orange curve also has σ and is not flat. Full answer: **σ' ≈ 0, and MSE's ∂ℓ/∂p is bounded, so their product ≈ 0; cross-entropy's −1/p grows and makes up for the small σ'.** The point is which loss σ is paired with, not whether σ is there.

## 4. What is z? (the logit)

`z = x·w` is the model's raw **score** before σ: "how confident am I that this house sells".
- z ≫ 0 → p ≈ 1; z = 0 → p = 0.5; z ≪ 0 → p ≈ 0.
- In linear regression, z **is** the prediction (ŷ = z). In logistic regression it is an intermediate value; the prediction is p = σ(z).
- Also called the **logit**: `z = log(p / (1 - p))` (log-odds). PyTorch's `BCEWithLogitsLoss` takes z, not p.

## 5. Derivation

**Step 1** (one sample, treat p as a variable and y as a constant). My first answer `-y^2 / (p(1 - p))` was wrong (check: y = 1 should give −1/p). Splitting into two terms:
- `d/dp [-y log p] = -y/p`
- `d/dp [-(1 - y) log(1 - p)] = -(1 - y) * 1/(1 - p) * (-1) = +(1 - y)/(1 - p)` (the two minus signs cancel)
- Combine: `∂ℓ/∂p = (p - y) / (p(1 - p))`. Check y = 1: `-1/p` ✓

**Step 2** (z → p): `∂ℓ/∂z = (p - y)/(p(1 - p)) * p(1 - p) = p - y`. **σ' cancels here.**

**Step 3** (n samples, `z = Xw`, `L = (1/n) Σ_i ℓ_i`):
1. `∂L/∂z_i = (1/n)(p_i - y_i)`, so `∂L/∂z = (1/n)(p - y)`, shape **(n,)**. (I first wrote `(d,)`. Rule: **a gradient has the same shape as the thing you differentiate with respect to** — z has n entries, one score per sample.)
2. `∂z_i/∂w_j = X_ij` (same as `r = Xw - y` yesterday).
3. `w_j` affects every `z_i`: `∂L/∂w_j = (1/n) Σ_i (p_i - y_i) X_ij`.
4. With j fixed and i varying, `X_ij` walks down **column j of X** (not "w_j" — that's one weight, a single number). So entry j = `(1/n) X[:, j] · (p - y)`.

```
∇L = (1/n) * X^T (σ(Xw) - y)        (d, n) @ (n,) -> (d,)
```

## 6. Side questions: where the transpose "goes", and what K is

**My idea**: write `(p - y)^T X` instead and no transpose is needed. Correct: a vector times a matrix dots the vector with each **column**. The transpose doesn't disappear, it moves: `(p - y)^T X = (X^T (p - y))^T`. In NumPy 1-D arrays have no orientation, so `(p - y) @ X` and `X.T @ (p - y)` give the same `(d,)` array.

**Why `X.T @ dZ` is the standard form**: with several outputs, dZ is a matrix and the order matters.

Softmax recap (Week 2): K classes, e.g. "sold within a week / within a month / not sold" (K = 3). Each class has its own column of W and its own score; softmax turns K scores into K probabilities that sum to 1.

![Softmax recap](figures/softmax-recap.png)

- `W (d, K)`, `Z = XW (n, K)`, `P, Y, dZ = P - Y` all `(n, K)` (rows = samples, columns = classes).
- `dW = X^T @ dZ`: `(d, n) @ (n, K) -> (d, K)` ✓. Each cell = a column of X · a column of dZ (both n numbers).
- `dZ @ X`: `(n, K) @ (n, d)` does not work.

![Why dW = X^T dZ](figures/xt-dz-grid.png)

**K = number of classes**: sold/not sold 2, MNIST digits 10, ImageNet 1000, an LLM predicting the next token = vocabulary size (tens of thousands). Next-token prediction is softmax + cross-entropy, so this gradient shows up again in CS336.
Two classes need only **one** score: P(not sold) = 1 − p. That's why logistic regression has one column w and uses σ; σ is softmax with K = 2 (provable with shift invariance — try later).

Today K = 1 column, so dZ is just the `(n,)` vector p − y and either order works.

## 7. Worked example

`X = [[1, 2], [3, 1]]`, `y = [1, 0]`, `w = [0, 0]`, n = 2
- `z = [0, 0]`, `p = [1/2, 1/2]`, `p - y = [-1/2, 1/2]`
- Element-wise: `∂L/∂w1 = 1/2 * (-1/2 * 1 + 1/2 * 3) = 1/2`, `∂L/∂w2 = 1/2 * (-1/2 * 2 + 1/2 * 1) = -1/4`
- Matrix: `1/2 * X^T (p - y) = 1/2 * [1, -1/2] = [1/2, -1/4]` ✓ same

Meaning (error × feature): house 1 sold but got only 0.5 (under-predicted); house 2 didn't sell but got 0.5 (over-predicted).
- Feature 2 is larger for house 1 (2 > 1): raise house 1's score → increase w2. Gradient −1/4, so `w - lr * grad` increases w2 ✓
- Feature 1 is larger for house 2 (3 > 1): lower house 2's score → decrease w1. Gradient +1/2 ✓

## 8. Comparing with MSE

```
linear + MSE:            ∇L = (2/n) * X^T (Xw - y)
logistic + cross-entropy: ∇L = (1/n) * X^T (σ(Xw) - y)
```

- **Same**: `X^T × (prediction − truth)`. X^T comes from the shared linear layer `z = Xw`; (prediction − truth) is the gradient at z. The 2 vs 1 is just the derivative of the square.
- **Different**: forward, the prediction has a σ. Backward, the key point: **no σ' in the gradient**. With MSE on top of σ it would be `(2/n) X^T [(p - y) ⊙ σ'(z)]`, the flat-curve problem from §3.
- Not a coincidence: each output type has a **matching** loss (real → MSE, probability → cross-entropy), and with the matching loss the gradient at z is always prediction − truth. Why they match: Week 4, maximum likelihood.

## 9. Mistakes to remember

- **X^T reason (twice today)**: "looks nice" / "shapes don't match otherwise". The reason is *column j of X dotted with the error; columns must become rows*. Shapes only check it.
- **Shape of ∂L/∂z**: wrote `(d,)`, should be `(n,)`. Ask "one number, n numbers, or d numbers?"
- **"Column j" ≠ w_j**: column j of X is the feature j of all samples `(n,)`; w_j is one weight.
- **Derivative of log(1 − p)**: split into terms first, track the inner −1; check with y = 1.
- Write indices in sums (`Σ_i (p_i - y_i) X_ij`), not `Σ (p - y) X`.

## 10. For the Session 5 self-check (say it without notes)

- Why X^T? (one sentence: entry j = column j of X · error; columns must act as rows)
- Why is the gradient of L w.r.t. z shaped `(n,)` and w.r.t. w shaped `(d,)`?
- Why does the σ' cancel with cross-entropy but not with MSE?

## Next

Session 4 (12-10): `numerical_grad` with central differences, first checked on `f(w) = ||w||^2` (gradient should be 2w). Copy `w` before changing `w[i]`.
Optional: 3Blue1Brown Deep Learning Part 3 (backprop intuition).
