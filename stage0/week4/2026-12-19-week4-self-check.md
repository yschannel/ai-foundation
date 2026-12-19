# Week 4 Self-Check: Log, MLE vs Bayes, Cross-Entropy = MLE

- Date: 2026-12-19
- Time spent: 20 min
- Stage: Stage 0 / Week 4 / Session 5: spoken self-check (no notes), week 4 wrap-up
- Key lesson: the chain **y ~ Bernoulli(p) → independent → product → log → max ℓ ⇔ min −ℓ/n = cross-entropy** starts from seeing the label as a *random variable*.

## Q1. Why take the log?

1. **Derivatives**: product → sum, exponents → coefficients. p⁷(1−p)³ → 7 log p + 3 log(1−p), differentiate term by term, no product rule.
2. **Numerics (underflow)**: float64's smallest positive number is ~10⁻³⁰⁸. 0.5¹⁰⁰⁰⁰ ≈ 10⁻³⁰¹⁰ → stored as 0, and every later factor is wasted. After the log the tiny product becomes a sum of ordinary negative numbers (10000 · log 0.5 ≈ −6931), which float64 stores easily.

My first answer was just "方便计算": too vague. A self-check answer must name the mechanism.

## Q2. MLE vs Bayesian estimation with a prior

Coin flipped 3 times, 3 heads:

- **MLE** uses only the data: "which p best explains these 3 flips?" → p̂ = 1. Not reasonable: 3 flips are mostly luck.
- **Bayes** combines a prior with the data: "I believed most coins are fair, then I saw this; what is p now?" → pulled toward 1/2, somewhere between 1/2 and 1.
- **More data → they agree** (700/1000 heads → both ≈ 0.7). The prior only matters when data is scarce.
- Preview for deep learning: p̂ = 1 is **overfitting** on tiny data. **Regularization** (adding λ‖w‖² to the loss) is mathematically a prior saying "w shouldn't be large".

## Q3. Why is minimizing cross-entropy = maximum likelihood?

> Treat each label y as a Bernoulli variable with parameter p = σ(x·w); one sample's probability is p^y (1−p)^(1−y). Samples are independent, so the likelihood of the whole dataset is the product over all samples; the log turns it into a sum, the log-likelihood ℓ(w). MLE looks for the w that maximizes ℓ; maximizing ℓ is the same as minimizing −ℓ/n, which is exactly the cross-entropy. So both find the same w.

My first version had the right backbone but missed three links: (1) y as a **Bernoulli variable**, not just "the true label"; (2) **independence → multiply over samples**; (3) **max ℓ ⇔ min −ℓ/n** (this is what "=" in the title means).

## Gap filled: what is a Bernoulli random variable?

- **Random variable**: the outcome of a random experiment written as a number (coin: heads 1, tails 0). Outcome unknown beforehand; probabilities of each outcome fixed.
- **Bernoulli**: only two outcomes, 1 or 0, one parameter p: P(1) = p, P(0) = 1 − p.
- **Why labels are random**: samples with the same features don't always have the same label (100 similar emails, 80 spam). So each sample gets its own "coin" with P(y=1) = pᵢ, and the model's job is to estimate pᵢ = σ(xᵢ·w).

| | coin (12-15) | logistic regression |
| --- | --- | --- |
| outcome | heads 1 / tails 0 | yes 1 / no 0 |
| parameter | one shared p | **one pᵢ per sample** |
| where p comes from | estimated directly | computed as σ(xᵢ·w) |

Check: a student answers a multiple-choice question, model says 0.6 → 1 = correct, 0 = wrong, p = 0.6, y ~ Bernoulli(0.6). ✓

## Week 4 status

All five sessions done. Next: week 5, linear and logistic regression from scratch (uses week 2 vectorization, week 3 gradients, week 4 losses).
