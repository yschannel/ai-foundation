# Stage 0 Self-Check and Wrap-Up

- Date: 2026-12-23
- Time spent: 40 min
- Stage: Stage 0 / Week 5 / Session 5: spoken self-check (no notes), stage 0 acceptance
- Key lesson: **the whole of logistic regression is one chain: y ~ Bernoulli(p) → likelihood → log → negate → divide by n = cross-entropy → gradient → update.**

## 1. Logistic regression from start to end

n samples, d features (bias column included).

| step | formula | shape |
| --- | --- | --- |
| model of y | yᵢ ~ Bernoulli(pᵢ) | (n,) |
| probability | p = σ(X @ w) | (n, d) @ (d,) → (n,) |
| loss | L = −(1/n) Σ [yᵢ ln pᵢ + (1 − yᵢ) ln(1 − pᵢ)] | scalar |
| gradient | ∇L = (1/n) X.T @ (p − y) | (d, n) @ (n,) → (d,) |
| update | w ← w − lr · ∇L | (d,) |
| prediction | 1 if p ≥ 0.5, else 0 | (n,) |

From likelihood to loss, with y = 1, 0, 1 and p = 0.9, 0.2, 0.7:

1. Likelihood: 0.9 × **(1 − 0.2)** × 0.7 = 0.504.
2. Log: product → sum, easy to differentiate, no underflow.
3. Negate: maximizing becomes minimizing.
4. Divide by n: the loss does not depend on the number of samples. L = −ln(0.504) / 3 ≈ 0.228.

## 2. Learning rate and the two solvers

- If lr is too large, 1 − lr × steepness drops below −1: every step lands on the other side, further from the minimum, so the loss rises.
- Loss rising? Run a gradient check in the first few steps. If it passes, lr is the problem.
- The normal equation computes the lowest point of the MSE bowl directly; gradient descent walks to the same point. They differ if GD has not arrived yet (too few steps, unsuitable lr), or if XᵀX is not invertible and there are many lowest points.
- Logistic regression has σ inside the gradient, so "gradient = 0" is not a linear system and has no general closed form.

## 3. Weeks 1–4 spot check

- `A - A.mean(axis=1)` fails for A (3, 4). Use `keepdims=True` or `[:, None]`.
- softmax([1000, 1001]) overflows: inf / inf = nan. Subtracting the max multiplies numerator and denominator by the same factor, which cancels.
- Distance matrix: `X[:, None, :] - X[None, :, :]` → (n, n, d); square, sum over the last axis, square root → (n, n).
- 7 heads in 10: p⁷(1 − p)³ → 7/p − 3/(1 − p) = 0 → p = 0.7.
- Gaussian MLE: μ̂ is the sample mean, σ̂² divides by **n**.

## 4. What I got wrong the first time

| my answer | correct |
| --- | --- |
| diverges because the factor is above 1 | its **absolute value** is above 1; the factor itself is below −1 |
| the factor multiplies w | it multiplies the distance from w to the minimum |
| cross-entropy gradient has 2/n | 1/n. The 2 in MSE comes from differentiating the square |
| update: w − lr · L(w) | subtract the **gradient**. NumPy would broadcast the scalar loss without any error |
| Gaussian MLE variance divides by n − 1 | n. Dividing by n − 1 is the unbiased estimate, which corrects the underestimation |
| likelihood = 0.9 × 0.7 | the y = 0 sample counts too, with 1 − p. This is where (1 − y) ln(1 − p) comes from |
| distance matrix adds the two arrays | it subtracts them |

After the corrections I answered fresh questions on the first two weak spots (coefficients, likelihood) and on the variance correctly.

## 5. Stage 0 status

All six items of the acceptance checklist are done. Worth another quick look before stage 1: the softmax formula and the likelihood → cross-entropy chain.

Next: stage 1, neural networks by hand (Karpathy's *Zero to Hero*, starting with micrograd).
