# Logistic Regression, Learning Rate and Gradient Check

- Date: 2026-12-23
- Time spent: 1 h 10 min (theory 40 min, code 30 min)
- Stage: Stage 0 / Week 5 / Sessions 3 and 4 (theory of both first, then the code of both)
- Code: `train.py` (`predict_proba`, `predict`, `accuracy`, `grad_check`), `experiments.py logistic`, `experiments.py lr`
- Key lesson: **each gradient step multiplies the distance to the minimum by (1 − lr × steepness). If its absolute value is above 1 in any direction, training diverges.**

## 1. Decision boundary

- z = w₁x₁ + w₂x₂ + b, p = σ(z) = P(y = 1 | x). Predict 1 if p ≥ 0.5, otherwise 0.
- p = 0.5 exactly when z = 0, so the boundary is w₁x₁ + w₂x₂ + b = 0: a straight line in 2-D.
- σ is curved, but it only turns z into a probability. It does not bend the boundary, which is why logistic regression is a **linear classifier**.

Example: w = (1, 2), b = −3.

| point | z | p | class |
| --- | --- | --- | --- |
| (2, 1) | 1 | > 0.5 | 1 |
| (0, 1) | −1 | < 0.5 | 0 |
| (1, 1), (3, 0) | 0 | = 0.5 | on the boundary |

## 2. What the size of w does

Multiply w and b by 10: the line does not move, but z at (2, 1) goes from 1 to 10 and p from 0.73 to 0.99995.

- The distance to the line is unchanged. The model is only more *confident*, so the loss of a correctly classified point falls.
- If the classes are perfectly separable, w keeps growing. The loss approaches 0 but never reaches it, because σ(z) < 1.
- If the classes overlap, a larger w makes misclassified points very expensive, so w settles at a finite value.

## 3. Learning rate

Toy loss L(w) = (w − 3)²: new (w − 3) = (1 − 2·lr)(w − 3).

| lr | factor | behaviour |
| --- | --- | --- |
| 0.01 | 0.98 | too slow |
| 0.5 | 0 | reaches the minimum in one step |
| 0.9 | −0.8 | jumps from side to side, still converges |
| 1.1 | −1.2 | jumps further each time, diverges |

- A negative factor only means "lands on the other side". Its absolute value decides convergence.
- With lr = 0.9, w oscillates but the loss does not: 9 → 5.76 → 3.69. The loss depends on the distance, not on the side.
- In general: factor = 1 − lr × steepness, so the limit is lr = 2 / steepness.
- The toy loss and the MSE are different bowls. Toy: steepness 2, limit 1. MSE on our data: steepest direction about 3.36, limit about 0.596.

## 4. Feature scaling

- Multiplying one column by 100 makes that direction about 100² = 10000 times steeper. The old lr diverges, and an lr small enough to be safe is far too slow for the other directions.
- Fix: standardize each column (subtract its mean, divide by its std).
- Standardize **before** `add_bias`: the column of ones has std 0.

## 5. When to run a gradient check

Rounding error in the numerical gradient stays tiny but roughly constant (say 1e-11). The relative error compares it with the gradient itself:

| when | gradient size | relative error (correct formula) |
| --- | --- | --- |
| early in training | 10 | about 5e-13 |
| near the minimum | 1e-11 | about 0.5, looks completely wrong |

A real bug, such as a missing factor 2, scales with the gradient (about 0.33 at any time), so it is still visible early. **Check early, while the gradient is large.**

## 6. Predictions before running `experiments.py lr`

| lr | my prediction | result |
| --- | --- | --- |
| 0.005 | extremely slow decrease | ✓ still 3.229 after 100 steps |
| 0.1 | slow decrease | ✗ the fastest of the four, flat after about 25 steps (0.3067) |
| 0.57 | fairly fast, fits well | half right: converges to 0.3067, but slower than 0.1 (about 75 steps) |
| 0.62 | fast, ends slightly below the true value | ✗ diverges to 1.081e+08 |

Lesson: a larger lr is not always faster (at 0.57 the factor in the steepest direction is about −0.91, so most of each step is spent jumping across), and no lr can push the loss below the minimum, 0.3067.

## 7. Code and pitfalls

```python
def predict_proba(w, X):
    return sigmoid(X @ w)

def predict(w, X, threshold=0.5):
    return (predict_proba(w, X) >= threshold).astype(float)

def accuracy(y_pred, y):
    return np.mean(y_pred == y)

def grad_check(loss_fn, grad_fn, w):
    return rel_error(grad_fn(w), numerical_grad(loss_fn, w))
```

- These functions are used *after* training: X → probabilities → labels → fraction correct.
- Train on cross-entropy, report accuracy. A tiny change in w usually flips no label, so accuracy has zero gradient almost everywhere.
- `np.mean` of a boolean array is the fraction of `True`.

Pitfalls I hit:
- Wrote `>` instead of `>=` in `predict`. The tests did not catch it, because no test checks p = 0.5 exactly.
- Divided by the gradients again in `grad_check`. `rel_error` already contains the denominator, and dividing by a (3,) vector gives a (3,) result instead of one float.

## 8. Experiments

### Logistic regression

![Loss and decision boundary](figures/logistic-boundary.png)

Two clouds of 100 points centred at (−1.5, −1.5) and (1.5, 1.5), lr = 0.5, 500 steps.

- w = (2.6969, 2.7738, 0.1704), accuracy 0.98 (4 of 200 points wrong: the clouds overlap a little).
- With w = 0 every p is 0.5, so the starting loss is −ln 0.5 ≈ 0.693. This is a useful sanity check for any binary classifier that starts from zero.
- w₁ ≈ w₂ and b ≈ 0, so the boundary is close to x₂ = −x₁, as I predicted.
- I pictured the line slowly rotating into place. That fits a random start. From w = 0 there is no line at first, and the first step already points w from one class centre to the other. After that, training mostly makes w larger.

### Learning rate

![Learning rates](figures/learning-rate.png)

- The four curves match section 3: too small, good, oscillating but converging, diverging. The limit is about 0.596, so 0.57 and 0.62 sit on opposite sides of it.
- Gradient check after 3 steps: about 3e-12 to 1e-11 in all four runs, so the gradient formula is correct. The diverging run passes too: **divergence comes from lr, not from a wrong gradient.**

## Next

Session 5: oral self-check and the stage 0 checklist: [2026-12-23-stage0-self-check.md](2026-12-23-stage0-self-check.md).
