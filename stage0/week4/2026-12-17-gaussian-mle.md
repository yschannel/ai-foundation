# Gaussian MLE: Density, Derivation, n vs n − 1

- Date: 2026-12-17 (session ran past midnight, still counted as 12-17)
- Time spent: 1 h 20 min
- Stage: Stage 0 / Week 4 / Session 3: probability density, where the Gaussian formula comes from, MLE of μ and σ², biased variance, code (`mle.py`)
- Code: `mle.py`, `test_mle.py` (17 passed)
- Handwritten derivation: `derivations/2026-12-17-gaussian-mle.jpg`
- Key lesson: **μ̂ = sample mean, σ̂² = (1/n) Σ(xᵢ − μ̂)²**. The MLE variance divides by n, so it is biased low; `np.var` defaults to this (`ddof=0`).

## 1. New concept: probability density

For continuous data, P(X = 172.000…) = 0: infinitely many values can't each get positive probability. Instead:

- Only intervals get probability, and it is the **area** under the curve: P(a ≤ X ≤ b) = ∫ₐᵇ f(x) dx.
- f(x) itself is **probability per unit length** (like mass density). It can be **> 1**; only the total area must be 1.
- For MLE nothing changes: use f(xᵢ) instead of P(xᵢ). Independent → multiply → log → differentiate.

## 2. Where the Gaussian formula comes from

$$f(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

Built as a design problem, piece by piece:

| Step | Piece | Why |
| --- | --- | --- |
| 1 | e^(−x²) | symmetric bell, decays very fast (far points are almost impossible) |
| 2 | x → (x − μ) | move the peak to μ |
| 3 | divide by 2σ² | adjustable width; the **2** makes the variance exactly σ² |
| 4 | 1/√(2πσ²) | makes total area 1 (Gaussian integral ∫e^(−t²/2)dt = √(2π)) |

Parameters: **μ = E[X]** (mean, location of the peak), **σ² = Var(X) = E[(X − μ)²]** (spread). σ is the standard deviation (same unit as x): ~68% of data within μ ± σ, ~95% within μ ± 2σ. These are the *true* parameters, unknown; MLE estimates them from the sample as μ̂, σ̂².

### Why the 2 in 2σ²

- e^(−t²/2) normalized has variance **1** (integration by parts: ∫t²e^(−t²/2)dt = √(2π)).
- e^(−t²) = e^(−(√2 t)²/2) is the same curve squeezed by √2 → variance **1/2**.
- So with 2σ², the parameter called σ² *is* the variance. Without the 2, the variance would be σ²/2.
- Bonuses: inflection points are exactly at μ ± σ; and in the μ-derivative the 2 cancels.

Why e^(−x²) at all (history): de Moivre saw binomial counts (many coin flips) approach this shape; Laplace / the **central limit theorem**: sums of many small independent effects tend to it, whatever each effect's distribution. Gauss (1809) went the other way: "which error distribution makes *averaging* the MLE?" → this curve. Normal distribution and the average come as a pair.

## 3. Derivation

1. Two points first: L = f(x₁)f(x₂) = (1/(2πσ²)) · exp(−[(x₁−μ)² + (x₂−μ)²] / (2σ²)).
   I first expanded the squares and regrouped into (x₁+x₂−μ)² + μ² − 2x₁x₂: algebraically correct but useless. **Keep Σ(xᵢ − μ)²**, it keeps the meaning "distance of each point from μ".
2. n points: **L(μ, σ²) = (2πσ²)^(−n/2) · exp(−Σ(xᵢ−μ)² / (2σ²))**
3. Log: **ℓ(μ, σ²) = −(n/2) ln(2πσ²) − Σ(xᵢ−μ)² / (2σ²)**
   - first term: only σ²; big σ² flattens the curve → penalty
   - second term: far points and small σ² → penalty
4. ∂ℓ/∂μ = Σ(xᵢ − μ) / σ² = 0 → **μ̂ = (1/n) Σxᵢ**. ∂²ℓ/∂μ² = −n/σ² < 0 → maximum.
5. Let v = σ² (treat it as one variable): ∂ℓ/∂v = −n/(2v) + Σ(xᵢ−μ)²/(2v²) = 0 → **σ̂² = (1/n) Σ(xᵢ − μ̂)²**

![Gaussian MLE](figures/gaussian-mle.png)

Left: same μ̂, three variances on the 8 demo points. Too narrow → points in the tails get crushed (ℓ = −22.8); too wide → every density is low (ℓ = −10.8); MLE balances both (ℓ = −7.1).

## 4. n or n − 1?

My intuition: distances measured from the sample mean are smaller, because the true mean isn't necessarily at the sample's center. Sharpened:

- μ̂ is exactly the c that **minimizes** Σ(xᵢ − c)² (that's what ∂ℓ/∂μ = 0 found). So Σ(xᵢ − μ̂)² ≤ Σ(xᵢ − μ)², always.
- On average: E[Σ(xᵢ − μ)²] = nσ², but E[Σ(xᵢ − μ̂)²] = **(n − 1)σ²** (uses Var(μ̂) = σ²/n, next semester).
- Divide by n − 1 → unbiased. "μ̂ used up one degree of freedom."

| | divides by | NumPy | property |
| --- | --- | --- | --- |
| MLE σ̂² | n | `np.var(x)` (`ddof=0`, default) | biased low by (n−1)/n |
| sample variance s² | n − 1 | `np.var(x, ddof=1)` | unbiased |

Right panel of the figure: n = 5, 20 000 trials, mean of σ̂² = 3.20 = (4/5)·4. In deep learning n is huge, the difference vanishes, and e.g. BatchNorm just divides by n.

## 5. Code

```python
def gaussian_log_likelihood(mu, var, x):
    return (-(len(x) / 2) * np.log(2 * np.pi * var)
            - ((x - np.asarray(mu)[..., None]) ** 2).sum(axis=-1) / (2 * var))

def gaussian_mle(x):
    n = len(x)
    mu_hat = (1 / n) * x.sum()
    var_hat = (1 / n) * ((x - mu_hat) ** 2).sum()
    return mu_hat, var_hat
```

Shapes: mu scalar → (1,), x − it → (n,), sum last axis → (). mu (m,) → (m, 1), x − it → (m, n), sum last axis → (m,).

Mistakes on the way:

| Mistake | Fix / lesson |
| --- | --- |
| `.sum(asix=1)` | typo → `axis` |
| `tuple(mu_hat, var_hat)` | `tuple()` takes **one** iterable; just `return mu_hat, var_hat` |
| `x[..., None] - mu` then `.sum(axis=0)`: tests passed, but scalar mu returned shape **(1,)** instead of () | the `None` axis is a seat reserved for mu; when mu is a scalar nothing fills it and it survives the sum. **Add the new axis to whatever may be an array (mu), not to x.** `np.isclose` and `<` broadcast, so the tests hid it |
| fixing the old version | `[0]` drops all but the first candidate; `.squeeze()` breaks when mu has exactly one element; `.reshape(np.shape(mu))` is safe: output shape follows the input |

Debugging habit: **print `.shape` step by step.** A loss of shape (1,) instead of () is a classic deep-learning bug.

## Self-check

1. Why can a density be larger than 1? What must equal 1?
2. Explain each of the four pieces of the Gaussian formula, including the 2 in 2σ².
3. Derive ℓ(μ, σ²), then μ̂ and σ̂². Why substitute v = σ²?
4. Why is Σ(xᵢ − μ̂)² never larger than Σ(xᵢ − μ)²? Which `ddof` matches the MLE?
5. Why did `x[..., None] - mu` give shape (1,) for a scalar mu?
