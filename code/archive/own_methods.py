"""The student's own CS4320 implementations (D37), adapted from `ML_Class_26-27/P3.py`.

P3 standardised the features by hand (ZMUV), trained logistic regression with a hand-written sigmoid
`h(x, w, b)` and gradient descent, and added L1 (sign) or L2 (2 * l2 * w) penalty gradients. This module
keeps that structure and changes only what the heart-murmur data needs:

- **More than two classes.** For K > 2 the sigmoid becomes its multi-class form, the softmax; for K = 2
  it is P3's sigmoid with one weight vector.
- **Class weights.** The loss is a weighted mean, with inverse-frequency ("balanced") weights from the
  training labels, so rare murmur types count as much as common ones (as everywhere in model C).
- **Step size and stopping.** P3 used a fixed rate of 0.01 for 10,000 iterations on 30 features. Here
  there are 3,340 features, so the step is 1 / L (L bounds how fast the gradient can change, which
  guarantees descent), with Nesterov momentum, and the loop stops once the weights stop moving.
- **L2 on the PCA scores.** With an L2 penalty the best weights always lie in the span of the training
  rows, so gradient descent runs on the full-rank PCA scores of the training rows (every component
  kept, nothing discarded) and maps back. Same model, about 7 times cheaper per iteration.
- **L1 by a proximal step.** P3's sign subgradient never makes a weight exactly 0 (noted in P3's report).
  After each gradient step, weights are shrunk toward 0 by step * l1 and set to 0 if they cross it.

The penalty is given as scikit-learn's C so the D34 grids carry over unchanged:
  sklearn minimises  C * sum_i s_i loss_i + 0.5 ||w||^2   (L2)   or   C * sum_i s_i loss_i + ||w||_1   (L1)
  dividing by C * sum_i s_i gives P3's form: weighted-mean loss + l2 ||w||^2  with  l2 = 1 / (2 C sum s_i),
  or + l1 ||w||_1 with l1 = 1 / (C sum s_i). The intercept is not penalised, as in sklearn and P3.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


class ZMUV(TransformerMixin, BaseEstimator):
    """Zero mean, unit variance from the training rows only (P3: `(x - mean) / std`).
    A constant feature keeps scale 1, so it maps to 0 instead of dividing by zero."""

    def fit(self, X, y=None):
        # Learn each feature's average and spread from the training children only. Test children
        # are later scaled with these same numbers, so nothing about them leaks into training.
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(0)
        std = X.std(0)
        std[std < 10 * np.finfo(np.float64).eps] = 1.0
        self.std_ = std
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_


def h(x, w, b):
    """P3's hypothesis: the sigmoid of x . w + b (K = 2), or its multi-class form, the softmax (K > 2)."""
    s = x @ w + b  # weighted sum of the features: one score per class
    if s.ndim == 1:
        return 1.0 / (1.0 + np.exp(-s))  # sigmoid: turns the score into a probability between 0 and 1
    # Softmax: turn the class scores into probabilities that add up to 1.
    s = s - s.max(1, keepdims=True)  # subtract the largest score first so exp() can't overflow
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def gradient_descent(x, Y, sw, l2=0.0, l1=0.0, max_iter=20000, tol=1e-5):
    """P3's loop: difference = h - y, gradient = x^T difference (weighted mean) + 2 * l2 * w; w -= step * gradient.
    Y is the 0/1 target (n,) for K = 2 or one-hot (n, K). Returns (w, b, iterations)."""
    n, d = x.shape
    sw = sw / sw.sum()
    shape = (d,) if Y.ndim == 1 else (d, Y.shape[1])
    curv = 0.25 if Y.ndim == 1 else 0.5  # sigmoid / softmax curvature bounds
    L = curv * (np.linalg.norm(x * np.sqrt(sw)[:, None], 2) ** 2 + 1.0) + 2 * l2  # +1: the intercept column
    step = 1.0 / L  # largest step that is guaranteed not to overshoot
    w, b = np.zeros(shape), np.zeros(shape[1:])  # start with all weights at 0
    vw, vb, t = w.copy(), b.copy(), 1.0
    for it in range(1, max_iter + 1):
        diff = h(x, vw, vb) - Y  # prediction error per child: predicted probability - true label
        diff = diff * (sw if Y.ndim == 1 else sw[:, None])  # rare-class children count more
        gw = x.T @ diff + 2 * l2 * vw  # gradient: which way each weight should move (+ L2 pull to 0)
        gb = diff.sum(0)
        w_new, b_new = vw - step * gw, vb - step * gb  # take a step downhill
        if l1 > 0:  # proximal step: shrink toward 0 by step * l1; exact zeros allowed
            w_new = np.sign(w_new) * np.maximum(np.abs(w_new) - step * l1, 0.0)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))  # Nesterov momentum
        mom = (t - 1) / t_new
        moved = np.sqrt(np.sum((w_new - w) ** 2) + np.sum((b_new - b) ** 2)) / step
        vw, vb = w_new + mom * (w_new - w), b_new + mom * (b_new - b)
        w, b, t = w_new, b_new, t_new
        if moved < tol:  # stop once the weights have stopped changing
            break
    return w, b, it


def balanced_sample_weights(y):
    vals, counts = np.unique(y, return_counts=True)
    w = {v: len(y) / (len(vals) * c) for v, c in zip(vals, counts)}
    return np.array([w[v] for v in y], dtype=np.float64)


class OwnLogisticRegression(ClassifierMixin, BaseEstimator):
    """Class-weighted logistic regression trained by the student's gradient descent (see module docstring).

    penalty "l2": gradient descent on the full-rank PCA scores of the training rows (exact).
    penalty "l1": proximal gradient descent on the features themselves.
    """

    def __init__(self, C=1.0, penalty="l2", max_iter=20000, tol=1e-5):
        self.C = C
        self.penalty = penalty
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, yi = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        sw = balanced_sample_weights(yi)
        Y = (yi == 1).astype(np.float64) if K == 2 else np.eye(K)[yi]
        if self.penalty == "l2":
            l2 = 1.0 / (2 * self.C * sw.sum())
            # row space of X (centred rows + the mean direction): w = V u loses nothing under an L2 penalty
            _, S, Vt = np.linalg.svd(X, full_matrices=False)
            r = int(np.sum(S > S[0] * 1e-10)) if len(S) else 0
            V = Vt[:r].T
            u, b, self.n_iter_ = gradient_descent(X @ V, Y, sw, l2=l2, max_iter=self.max_iter, tol=self.tol)
            w = V @ u
        elif self.penalty == "l1":
            l1 = 1.0 / (self.C * sw.sum())
            w, b, self.n_iter_ = gradient_descent(X, Y, sw, l1=l1, max_iter=self.max_iter, tol=self.tol)
        else:
            raise ValueError(self.penalty)
        self.coef_ = w[None, :] if K == 2 else w.T  # sklearn layout: (1, d) or (K, d)
        self.intercept_ = np.atleast_1d(b)
        return self

    def decision_function(self, X):
        s = np.asarray(X, dtype=np.float64) @ self.coef_.T + self.intercept_
        return s[:, 0] if s.shape[1] == 1 else s

    def predict_proba(self, X):
        s = self.decision_function(X)
        if s.ndim == 1:
            p = 1.0 / (1.0 + np.exp(-s))
            return np.column_stack([1 - p, p])
        return h(np.asarray(X, dtype=np.float64), self.coef_.T, self.intercept_)

    def predict(self, X):
        s = self.decision_function(X)
        idx = (s > 0).astype(int) if s.ndim == 1 else np.argmax(s, 1)
        return self.classes_[idx]
