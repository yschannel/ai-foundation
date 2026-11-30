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
    max = z[0]
    for v in z:
        if v > max:
            max = v

    c = []
    for v in z:
        c.append(v - max)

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