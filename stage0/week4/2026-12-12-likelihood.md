# Likelihood: Reading P(data | p) the Other Way Round

- Date: 2026-12-12 (ran past midnight; same study day)
- Time spent: 1 h
- Stage: Stage 0 / Week 4 / Session 1: warm-up (expectation, variance, conditional probability, Bayes, diagnostic Q3), introducing likelihood, the idea of MLE, a first look at prior / posterior
- Code: none this session (derivation-heavy week)
- Key lesson: **probability and likelihood are the same formula P(data | p), read in two directions.** Fix p and vary the data → probability. Fix the data and vary p → likelihood.

## 1. Warm-up (from memory)

| Item | My answer | Correction |
| --- | --- | --- |
| Expectation | "weighted average of all X" | Say what the weights are: `E[X] = Σ x · P(X = x)` |
| Variance | sum of (X − E[X])² / n; (ΣX² − E[X]²) / n | Definition: `Var(X) = E[(X − E[X])²] = E[X²] − (E[X])²`, no /n. The /n version is the variance of a **dataset** (each point weight 1/n). And the bracket was wrong: `(ΣXᵢ²)/n − (E[X])²`, don't divide E[X]² by n |
| Conditional probability | P(AB) / P(B) | ✓ (P(B) > 0) |
| Bayes + total probability | ✓ | ✓ |
| Diagnostic Q3 | 90 / (90 + 99×9) | ✓ ≈ 9.2% |

Diagnostic Q3 with names: A = has the disease, B = tests positive.

| Term | Meaning | Value |
| --- | --- | --- |
| P(A) | prior: disease rate | 0.01 |
| P(B \| A) | sensitivity | 0.9 |
| P(B \| ¬A) | false positive rate | 0.09 |
| P(B) | total probability: 0.9×0.01 + 0.09×0.99 | 0.0981 |
| P(A \| B) | 0.009 / 0.0981 | ≈ 0.092 |

## 2. Why we need likelihood

Everything so far asked: parameters known → how likely is some data?
Training asks the reverse: **the data is already here, the parameters are unknown → which parameters are best?** Likelihood is the tool for asking it that way.

Coin with heads probability p, flipped 3 times, result HHT:

```
P(HHT | p) = p · p · (1 − p) = p²(1 − p)
```

![Probability vs likelihood](figures/probability-vs-likelihood.png)

- Left: fix p = 0.5. The 8 possible outcomes are the random part; their probabilities sum to 1.
- Right: fix the data HHT. `L(p) = p²(1 − p)` scores each candidate p: how well does it explain what already happened?
- The orange bar and the orange dot are the same number (0.125), just read differently.

## 3. Likelihood does not have to integrate to 1

`∫₀¹ p²(1 − p) dp = 1/3 − 1/4 = 1/12`, not 1.

Why that is fine:
- In the MLE view, **p is fixed but unknown, not random.** The coin is that coin. What is random is the **data**: flip again and you may get something else.
- Normalization is over the random side: fix p, sum over all possible data = 1.
- L(p) is not a probability distribution over p, just a score table over candidate p's.

My first answer said "p is the random one". Wrong: the data is.

## 4. The table view: same cells, two reading directions

![Rows vs columns](figures/likelihood-table.png)

- Rows: candidate p. Columns: number of heads in 3 flips.
- A row (fix p) is a probability distribution, sums to 1.
- A column (fix the data) is the likelihood: sums to 1.275, and the MLE is its largest cell.
- This table counts "2 heads in any order", so the column is `3p²(1 − p)`. The 3 = C(3, 2) because HHT, HTH, THH are three disjoint orders, each with probability p²(1 − p). A constant factor stretches the curve but does not move its maximum, so derivations can drop it.

Detective picture: each candidate p is a suspect, the data is the evidence. Ask each suspect "if it were you, how likely is this evidence?" and choose the one under which the evidence is least surprising.

## 5. MLE in one sentence

**Write the probability of the observed data as a function of p (the likelihood), then find the p that maximizes it.** The result p̂ is called an *estimate*, not a prediction.

- HHT: `d/dp (p² − p³) = 2p − 3p² = 0` → p̂ = 2/3. My guess was 0.7 (that was the 10-flip diagnostic problem).
- In general for coins: p̂ = number of heads / number of flips.

**Use all the data, never pick one.** I twice drifted toward "choose the most common column / outcome". Wrong: the observed data is everything recorded, as a whole. With independent observations:

```
L(p) = P(x₁ | p) · P(x₂ | p) · … · P(xₙ | p)
```

Example, 3 rounds of 3 flips: HHT, HHH, THT → `p²(1 − p) · p³ · p(1 − p)² = p⁶(1 − p)³`, so p̂ = 6/9. Only the totals matter.

| Setting | One observation | Its probability |
| --- | --- | --- |
| Coin | H or T | p or 1 − p |
| Heights (Session 3) | a real number xᵢ | Gaussian density N(μ, σ²) at xᵢ |
| Logistic regression (Session 4) | a sample (xᵢ, yᵢ) | the model's probability for the true label |

**In deep learning:** p becomes the weights w, the data becomes the training set, and training means finding the w that makes the training set most probable. With millions of parameters we can't scan the table, so we climb with gradients (Week 3).

## 6. When MLE goes wrong: too little data

HHH → p̂ = 3/3 = 1, i.e. "this coin can never land tails".

- My answer: unreliable ✓, but my reason ("didn't pick the most frequent column") was wrong. We can't choose the column; the data fixes it.
- Real problem: **too few samples.** A p = 0.7 coin gives HHH with probability 0.343, nothing unusual. Claiming p = 1 from 3 flips is **overfitting**: memorizing the training data, leaving no room for unseen cases.
- In training: a model that predicts probability 1 and then sees the other label pays `−log(0) = ∞` (the same log problem as Week 2).
- Two fixes: more data, or add a prior (below).

## 7. Prior and posterior (preview of Session 5)

- **Prior:** what you believe about the parameter before seeing data. E.g. a coin from my wallet: "p is probably near 0.5".
- **Posterior:** the belief after updating with the data. In diagnostic Q3, prior 1% → posterior 9.2% after a positive test.

![MLE vs Bayes](figures/mle-vs-bayes.png)

MLE and Bayes are **two parallel routes, not two steps.** I first thought "MLE, then the posterior adjusts it" — wrong. They share the likelihood as an ingredient:

- MLE: likelihood only → argmax → p̂.
- Bayes: prior × likelihood → posterior, a distribution over p. With a uniform prior, `P(p | HHT) = L(p) / ∫L = 12p²(1 − p)`. The 1/12 from Section 3 is exactly the normalizer. Data updates the prior; nothing updates the MLE.

## Open question for Session 2

10 000 samples → the likelihood is a product of 10 000 numbers < 1. Two problems: the number underflows, and differentiating a huge product is painful. Fix: take the log.

My prediction (not run yet): `0.5 ** 10000` → 0, `0.5 ** 1000` → 0. Verify at the start of Session 2.

## Self-check

1. Same formula, two readings: what is fixed and what varies in each?
2. Why doesn't L(p) need to integrate to 1? Which side is random?
3. Say MLE in one sentence. What is p̂ for 7 heads in 10 flips, and why?
