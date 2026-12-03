"""Week 2, session 5: time loop vs vectorized versions.

Run from the week2 folder:
    ..\\week1\\.venv\\Scripts\\python.exe bench.py

Skeleton by Claude. The parts marked TODO are yours.
"""

# Predictions (before running):
# 1. n=1000: loop is about 1000x slower than A
# 2. n=1000: faster one is B (A or B)
# 3. n=1000, d=8: A's diff array is about 8 MB

import time

import numpy as np

from vec_funcs import (
    dist_matrix,
    dist_matrix_expanded,
    dist_matrix_loop,
    softmax_rows,
    softmax_rows_loop,
)

REPEAT = 5  # run each function this many times, keep the fastest


def best_time(fn, x, repeat=REPEAT):
    """Return the fastest wall-clock time (seconds) of fn(x) over `repeat` runs.

    Use time.perf_counter(). Call fn(x) once, measure only that call,
    repeat, and return the minimum.
    """
    # TODO: your code here
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(x)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return min(times)


def main():
    rng = np.random.default_rng(0)

    # ---- distance matrix ------------------------------------------------
    d = 8
    print(f"Distance matrix, d = {d}")
    print(f"{'n':>6} | {'loop (s)':>10} | {'A bcast (s)':>11} | {'B matmul (s)':>12} | {'loop/A':>7} | {'loop/B':>7}")
    for n in (100, 1000):
        X = rng.normal(size=(n, d))

        # TODO: time the three versions with best_time
        t_loop = best_time(dist_matrix_loop, X)
        t_a = best_time(dist_matrix, X)
        t_b = best_time(dist_matrix_expanded, X)

        print(f"{n:>6} | {t_loop:>10.5f} | {t_a:>11.5f} | {t_b:>12.5f} | {t_loop / t_a:>7.1f} | {t_loop / t_b:>7.1f}")

    # ---- row softmax ----------------------------------------------------
    k = 10
    print(f"\nRow softmax, k = {k}")
    print(f"{'n':>6} | {'loop (s)':>10} | {'vec (s)':>10} | {'loop/vec':>8}")
    for n in (100, 1000, 10000):
        x = rng.normal(size=(n, k))

        # TODO: time softmax_rows_loop and softmax_rows
        t_loop = best_time(softmax_rows_loop, x)
        t_vec = best_time(softmax_rows, x)

        print(f"{n:>6} | {t_loop:>10.5f} | {t_vec:>10.5f} | {t_loop / t_vec:>8.1f}")

    # ---- memory estimate --------------------------------------------------
    n = 1000
    # TODO: predict FIRST (write the number in a comment), then compute:
    # how many bytes is formula A's (n, n, d) float64 array?
    # how many bytes is formula B's biggest array, (n, n)?
    bytes_a = n * n * d * 8
    bytes_b = n * n * 8
    print(f"\nn = {n}, d = {d}: A diff array ~ {bytes_a / 1e6:.1f} MB, B gram ~ {bytes_b / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
