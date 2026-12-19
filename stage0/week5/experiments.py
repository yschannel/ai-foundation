"""Week 5: experiments and figures (harness by Claude; it only calls YOUR functions).

Run from the week5 folder after the TODOs in train.py are done:
    ..\\week1\\.venv\\Scripts\\python.exe experiments.py linear     # session 2
    ..\\week1\\.venv\\Scripts\\python.exe experiments.py logistic   # session 3
    ..\\week1\\.venv\\Scripts\\python.exe experiments.py lr         # session 4
Figures go to figures/.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data import make_blobs_2d, make_linear_data
from train import (accuracy, add_bias, grad_check, gradient_descent,
                   logistic_grad, logistic_loss, mse_grad, mse_loss,
                   normal_equation, predict)

FIG = Path(__file__).parent / "figures"


def linear():
    X, y = make_linear_data(n=100, noise=0.5, seed=0)
    Xb = add_bias(X)
    w_ne = normal_equation(Xb, y)
    w_gd, losses = gradient_descent(lambda w: mse_loss(w, Xb, y),
                                    lambda w: mse_grad(w, Xb, y), np.zeros(3), 0.1, 200)
    print("normal equation :", np.round(w_ne, 4))
    print("gradient descent:", np.round(w_gd, 4))
    print("true (w1, w2, b): [ 2. -3.  4.]")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(losses, label="gradient descent")
    ax.axhline(mse_loss(w_ne, Xb, y), ls="--", color="tab:orange", label="normal equation")
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("MSE")
    ax.set_title("Linear regression: GD approaches the closed form"); ax.legend()
    fig.savefig(FIG / "linear-gd-vs-normal.png", dpi=150, bbox_inches="tight")


def logistic():
    X, y = make_blobs_2d(n=200, gap=3.0, seed=0)
    Xb = add_bias(X)
    w, losses = gradient_descent(lambda w: logistic_loss(w, Xb, y),
                                 lambda w: logistic_grad(w, Xb, y), np.zeros(3), 0.5, 500)
    print("w =", np.round(w, 4), " accuracy =", accuracy(predict(w, Xb), y))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(losses); a1.set_xlabel("step"); a1.set_ylabel("cross-entropy"); a1.set_title("Loss")
    a2.scatter(*X[y == 0].T, s=12, label="y = 0"); a2.scatter(*X[y == 1].T, s=12, label="y = 1")
    xs = np.linspace(X[:, 0].min(), X[:, 0].max(), 2)
    a2.plot(xs, -(w[0] * xs + w[2]) / w[1], "k--", label="p = 0.5")   # w1 x1 + w2 x2 + b = 0
    a2.set_title("Decision boundary"); a2.legend()
    fig.savefig(FIG / "logistic-boundary.png", dpi=150, bbox_inches="tight")


def lr():
    X, y = make_linear_data(n=100, noise=0.5, seed=0)
    Xb = add_bias(X)
    loss = lambda w: mse_loss(w, Xb, y)
    grad = lambda w: mse_grad(w, Xb, y)
    fig, ax = plt.subplots(figsize=(6, 4))
    for rate in [0.005, 0.1, 0.57, 0.62]:
        w3, _ = gradient_descent(loss, grad, np.zeros(3), rate, 3)   # check early, while grad is large
        w, losses = gradient_descent(loss, grad, np.zeros(3), rate, 100)
        ax.plot(losses, label=f"lr = {rate}")
        print(f"lr = {rate:<5}  final loss = {losses[-1]:.4g}  "
              f"grad check after 3 steps = {grad_check(loss, grad, w3):.2e}")
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("MSE")
    ax.set_title("Learning rate: too small / good / too large"); ax.legend()
    fig.savefig(FIG / "learning-rate.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    {"linear": linear, "logistic": logistic, "lr": lr}[sys.argv[1] if len(sys.argv) > 1 else "linear"]()
