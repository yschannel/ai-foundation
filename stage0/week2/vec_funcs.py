"""Week 2: vectorized functions and their loop versions.

Rules:
- Write the function bodies yourself (only the skeleton is given).
- Before coding, write the shape of every intermediate variable as a comment.
- Vectorized versions: no Python loops.
- Loop versions (*_loop): plain loops, used only to check the vectorized ones.
"""

import math

import numpy as np


# ---------------------------------------------------------------------------
# Session 2: softmax
# ---------------------------------------------------------------------------

def softmax(z):
    """Softmax of a 1-D array (vectorized, numerically stable).

    Args:
        z: np.ndarray, shape (k,). Logits, any real numbers.

    Returns:
        np.ndarray, shape (k,), dtype float64. Every entry > 0 (or exactly 0
        after underflow), entries sum to 1.

    Requirements:
        - Subtract the max before exp, so z = [1000, 1001, 1002] works.
        - Do not modify the input array.
        - No Python loops.
    """
    # TODO: shapes first, e.g.
    #   z            (k,)
    #   shifted      ()
    #   e            (k,)
    #   total        ()
    #   out          (k,)
    shifted = z.max()
    e = np.exp(z - shifted)
    total = e.sum()
    return e / total


def softmax_loop(z):
    """Loop version of softmax for a 1-D array.

    Use plain Python loops and math.exp (not np.exp, not np.max, not np.sum).
    Still subtract the max first: math.exp(1000) raises OverflowError.

    Args:
        z: np.ndarray or list, shape (k,).

    Returns:
        np.ndarray, shape (k,), dtype float64.
    """
    # TODO
    z_max = z[0]
    for v in z:
        if v > z_max:
            z_max = v

    c = []
    for v in z:
        c.append(v - z_max)

    total = 0.0
    for v in c:
        total += math.exp(v)

    result = []
    for v in c:
        result.append(math.exp(v) / total)
    return np.array(result)


def softmax_rows(x):
    """Row-wise softmax (vectorized): each row is a separate softmax.

    Args:
        x: np.ndarray, shape (n, k). Row i = logits of sample i.

    Returns:
        np.ndarray, shape (n, k), dtype float64. Each row sums to 1.

    Requirements:
        - Subtract the max of EACH ROW (not the global max).
        - Divide by the sum of EACH ROW.
        - Think about keepdims: (3, 3) / (3,) does not raise an error,
          it silently computes the wrong thing.
        - No Python loops.
    """
    # TODO: shapes first
    #   x            (n, k)
    #   row_max      (n, 1)
    #   shifted      (n, k)
    #   e            (n, k)
    #   row_sum      (n, 1)
    #   out          (n, k)
    row_max = x.max(axis=1, keepdims=True)
    shifted = x - row_max
    e = np.exp(shifted)
    row_sum = e.sum(axis=1, keepdims=True)
    return e / row_sum
    

def softmax_rows_loop(x):
    """Loop version of row-wise softmax: call softmax() on each row.

    Args:
        x: np.ndarray, shape (n, k).

    Returns:
        np.ndarray, shape (n, k), dtype float64.
    """
    # TODO
    rows = []
    for row in x:
        rows.append(softmax(row))

    return np.array(rows)

# ---------------------------------------------------------------------------
# Session 3: cross-entropy
# ---------------------------------------------------------------------------

EPS = 1e-12  # smallest probability allowed inside log; use it in BOTH versions


def cross_entropy_loop(p, y):
    """Loop version of cross-entropy (write this one FIRST).

    Different route from the vectorized version: for each row, find the
    position where y is 1, and take the log of that single probability only.
    Use plain Python loops and math.log (not np.log, not y * ...).

    Args:
        p: np.ndarray, shape (n, k). Row i = predicted probabilities of sample i.
        y: np.ndarray, shape (n, k). One-hot labels: exactly one 1 per row.

    Returns:
        float. Average loss over the batch (mean over n, not sum).

    Requirements:
        - Must return a finite number even if some entries of p are exactly 0.
        - Do not modify the inputs.
    """
    # TODO: shapes first
    total = 0.0
    for p_row, y_row in zip(p, y):
        for prob, lable in zip(p_row, y_row):
            if lable == 1:
                safe_prob = max(prob, EPS)
                total -= math.log(safe_prob)
                break

    return total / len(p)



    


def cross_entropy(p, y):
    """Cross-entropy loss with one-hot labels (vectorized).

    Args:
        p: np.ndarray, shape (n, k). Row i = predicted probabilities of sample i.
        y: np.ndarray, shape (n, k). One-hot labels: exactly one 1 per row.

    Returns:
        float (0-d). Average loss over the batch (mean over n, not sum).

    Requirements:
        - Must return a finite number even if some entries of p are exactly 0,
          including entries where y is 0 (think: what is 0 * log(0)?).
        - Do not modify the inputs.
        - No Python loops.
    """
    # TODO: shapes first, e.g.
    #   p, y         (n, k)
    #   safe_p       (n, k)
    #   safe_log     (n, k)
    #   weighted     (n, k)
    #   per_sample   (n,)
    #   out          ()
    safe_p = np.clip(p, EPS, 1)
    safe_log = np.log(safe_p)
    weighted = -safe_log * y
    per_sample = weighted.sum(axis=1)
    return per_sample.mean()



# ---------------------------------------------------------------------------
# Session 4: distance matrix
# ---------------------------------------------------------------------------

def dist_matrix_loop(X):
    """Loop version of the Euclidean distance matrix (write this one FIRST).

    D[i, j] = sqrt( sum over k of (X[i, k] - X[j, k]) ** 2 )

    Use plain Python loops and math.sqrt (not np.sqrt, not np.sum, not @).
    Tip: create the output with np.zeros((n, n)) and fill it in.

    Args:
        X: np.ndarray, shape (n, d). Row i = point i.

    Returns:
        np.ndarray, shape (n, n), dtype float64.
    """
    # TODO
    n, d = X.shape
    result = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            sq_sum = 0.0
            for k in range(d):
                sq_sum += (X[i, k] - X[j, k]) ** 2
            result[i, j] = math.sqrt(sq_sum)
    return result
    


def dist_matrix(X):
    """Euclidean distance matrix, broadcast version (formula A, vectorized).

    Args:
        X: np.ndarray, shape (n, d). Row i = point i.

    Returns:
        np.ndarray, shape (n, n), dtype float64.
        D[i, j] = distance between point i and point j.
        Diagonal is 0, and D is symmetric.

    Requirements:
        - Build the "difference table" with None + broadcasting.
        - Element-wise math is np.xxx(a), not a.xxx().
        - No Python loops.
    """
    # TODO: shapes first
    #   X            (n, d)
    #   A            (n, 1, d)
    #   B            (1, n, d)
    #   diff         (n, n, d)
    #   sq           (n, n, d)
    #   sq_dist      (n, n)
    #   out          (n, n)
    A = X[:, None, :]
    B = X[None, :, :]
    diff = A - B
    sq = diff ** 2
    sq_dist = sq.sum(axis=2)
    out = np.sqrt(sq_dist)
    return out


def dist_matrix_expanded(X):
    """Euclidean distance matrix, expanded-formula version (formula B).

    Uses ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    so no (n, n, d) difference table is ever built.

    Args:
        X: np.ndarray, shape (n, d). Row i = point i.

    Returns:
        np.ndarray, shape (n, n), dtype float64. Same result as dist_matrix.

    Requirements:
        - All dot products x_i . x_j at once with ONE matrix product.
        - Squared norms ||x_i||^2 WITHOUT @ (per-row operation).
        - Decide (n, 1) vs (1, n) for the two norm terms.
        - Rounding can make tiny negatives (e.g. -1e-15): fix them BEFORE sqrt,
          otherwise np.sqrt gives nan.
        - No Python loops.
    """
    # TODO: shapes first
    #   X            (n, d)
    #   gram         (n, n)        all dot products
    #   sq_norm      (n,)        ||x_i||^2
    #   row_term     (n, 1)
    #   col_term     (1, n)
    #   sq_dist      (n, n)
    #   out          (n, n)
    gram = X @ X.T
    sq_norm = (X * X).sum(axis=1)
    row_term = sq_norm[:, None]
    col_term = sq_norm[None, :]
    sq_dist = row_term + col_term - 2 * gram
    out = np.sqrt(np.maximum(sq_dist, 0))
    np.fill_diagonal(out, 0)
    return out
