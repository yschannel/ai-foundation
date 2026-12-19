# Cross-Entropy = Negative Log-Likelihood (and MSE = Gaussian MLE)

- Date: 2026-12-19
- Time spent: 1 h
- Stage: Stage 0 / Week 4 / Session 4: logistic regression as a Bernoulli model, deriving cross-entropy from MLE, linear regression + Gaussian noise → MSE, code (`mle.py`)
- Code: `mle.py` (`logistic_nll`), `test_mle.py` (21 passed)
- Key lesson: **the loss is not chosen by taste; it follows from what we assume about how y is generated.** Bernoulli → cross-entropy, Gaussian noise → MSE.

## 0. Names (MSE vs MLE)

- **MSE = Mean Squared Error**: read it right to left: error (ŷ − y), squared, averaged → (1/n) Σ(ŷᵢ − yᵢ)². A *loss*: a number, a ruler.
- **MLE = Maximum Likelihood Estimation**: pick the parameter that makes the observed data most probable. A *method*: a principle.

## 1. Logistic regression as a Bernoulli model

- Model output pᵢ = σ(xᵢ·w) ∈ (0, 1) = "probability that sample i is class 1".
- So each label yᵢ ∈ {0, 1} is one coin flip: yᵢ ~ Bernoulli(pᵢ).
- Difference from the coin (12-15): there, one shared p; here, **each sample has its own pᵢ**, all controlled by the same w. The parameter we estimate is w.

**Notation** P(yᵢ | xᵢ; w): "probability of label yᵢ, given features xᵢ (the `|`), with parameters w (after the `;`)". E.g. spam filter says pᵢ = 0.8 → P(yᵢ=1 | …) = 0.8, P(yᵢ=0 | …) = 0.2.

One formula for both cases (the exponent works as a switch):

$$P(y_i \mid x_i; w) = p_i^{\,y_i}(1-p_i)^{1-y_i}$$

yᵢ = 1 → pᵢ; yᵢ = 0 → 1 − pᵢ. ✓

My first try was (xᵢw)^yᵢ: right idea (exponent as switch), but xᵢw ∈ (−∞, ∞) is not a probability (needs σ), and the (1 − p) factor was missing (x⁰ = 1, not 1 − p).

## 2. From one sample to the dataset

Samples independent → multiply:

1. L(w) = ∏ pᵢ^yᵢ (1 − pᵢ)^(1−yᵢ)
2. ℓ(w) = Σ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
3. −(1/n) ℓ(w) = −(1/n) Σ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ] = **week 3's `logistic_loss`** (binary cross-entropy)

- **Minus sign**: max ℓ and min −ℓ give the same w; we flip it because optimizers *minimize* (w −= lr · grad).
- **1/n**: it averages the **log-probability** per sample (not "average probability"). It (a) doesn't move the optimum (positive constant), and (b) keeps loss and gradient size independent of n, so the learning rate doesn't need retuning when the dataset grows (test: same data ×10 → same loss).

## 3. Linear regression + Gaussian noise → MSE

Model: yᵢ = xᵢw + εᵢ, εᵢ ~ N(0, σ²), i.e. **yᵢ ~ N(xᵢw, σ²)**.

House-price picture: xᵢ = area, xᵢw = predicted price (300 万, centre of the bell), yᵢ = actual price (315 万, where it landed), εᵢ = everything the model ignores (floor, decoration…). Each yᵢ comes from **its own bell**, centred at xᵢw.

Role swap vs 12-17 (my mistake today: I kept xᵢ as the data and lost yᵢ):

| | 12-17 | today |
| --- | --- | --- |
| observed data | xᵢ | **yᵢ** |
| mean | μ | **xᵢw** |

$$\ell(w) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{\sum_i (y_i - x_i w)^2}{2\sigma^2}$$

Drop terms without w and the positive constant 1/(2σ²) → maximize ℓ ⇔ minimize Σ(yᵢ − xᵢw)² → ÷ n = **MSE**.

Warning sign to remember: if yᵢ disappears from the loss, the model has nothing to learn from.

**Why σ² doesn't matter**: dividing a function by a positive number only squashes the curve; the lowest point stays where it is ((w − 3)² and (w − 3)²/10 both bottom out at w = 3). So training with MSE never needs to know how big the noise is.

| model | assumption on y | MLE gives |
| --- | --- | --- |
| logistic regression | Bernoulli(pᵢ) | cross-entropy |
| linear regression | N(xᵢw, σ²) | MSE |

## 4. Code: `logistic_nll`

```python
p = sigmoid(X @ w).clip(eps, 1 - eps)
lp = y * np.log(p) + (1 - y) * np.log(1 - p)
return -lp.mean()
```

Bugs on the first run (1 test failed): second term used `log(p)` instead of `log(1 - p)`; clip upper bound was 1 instead of 1 − eps (log(1 − p) needs p < 1).

Use sum of logs, never `np.prod` of probabilities (underflow, session 2).

### Shapes (spam example: n emails, d features)

```
X (n, d) @ w (d,) → scores (n,) → sigmoid → p (n,)
p, y (n,) elementwise → lp (n,) → mean → scalar
```

Rule: **n follows samples, d follows features.** Per-sample things (rows of X, p, y) have n; shared things (w) only have d. Check: 4 emails × 5 features → X (4, 5), w (5,), p (4,).
