"""Small conditional ARMA forecast-feature transformer for failure-risk models."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ARMAWindowFeatures(BaseEstimator, TransformerMixin):
    """Map each short observation window to ARMA forecast features.

    A two-stage least-squares ARMA(p,q) approximation is computed independently
    for each observed channel in each window. Forecast means and innovation
    scales feed a logistic risk head; ARMA alone is not a failure classifier.
    """
    def __init__(self, p=1, q=1, window=6):
        self.p = p
        self.q = q
        self.window = window

    def fit(self, X, y=None):
        if self.p not in (1, 2) or self.q not in (0, 1):
            raise ValueError('Supported ARMA orders are p in {1,2}, q in {0,1}')
        if self.window <= self.p + self.q:
            raise ValueError('ARMA window must exceed p + q')
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.window * 7:
            raise ValueError(f'Expected (n, {self.window * 7}) flattened observation windows')
        n, channels = X.shape[0], 7
        seq = X.reshape(n, self.window, channels)
        p = int(self.p)
        target = seq[:, p:, :]
        lags = [seq[:, p-lag:-lag, :] for lag in range(1, p+1)]
        centered_target = target - target.mean(axis=1, keepdims=True)
        centered_lags = [lag - lag.mean(axis=1, keepdims=True) for lag in lags]
        if p == 1:
            denom = np.sum(centered_lags[0] ** 2, axis=1)
            phi1 = np.sum(centered_lags[0] * centered_target, axis=1) / np.maximum(denom, 1e-10)
            coefs = [np.clip(phi1, -0.98, 0.98)]
        else:
            a, b = centered_lags
            aa = np.sum(a*a, axis=1) + 1e-8
            bb = np.sum(b*b, axis=1) + 1e-8
            ab = np.sum(a*b, axis=1)
            ay = np.sum(a*centered_target, axis=1)
            by = np.sum(b*centered_target, axis=1)
            det = np.maximum(aa*bb - ab*ab, 1e-10)
            phi1 = (ay*bb - by*ab) / det
            phi2 = (by*aa - ay*ab) / det
            coefs = [np.clip(phi1, -0.98, 0.98), np.clip(phi2, -0.98, 0.98)]
        intercept = target.mean(axis=1) - sum(c*lag.mean(axis=1) for c, lag in zip(coefs, lags))
        residual = target - intercept[:, None, :] - sum(c[:, None, :]*lag for c, lag in zip(coefs, lags))
        if self.q == 1 and residual.shape[1] > 1:
            prev, cur = residual[:, :-1, :], residual[:, 1:, :]
            theta = np.sum(prev*cur, axis=1) / np.maximum(np.sum(prev*prev, axis=1), 1e-10)
            theta = np.clip(theta, -0.95, 0.95)
        else:
            theta = np.zeros((n, channels), dtype=float)
        innovations = np.empty_like(residual)
        innovations[:, 0, :] = residual[:, 0, :]
        for t in range(1, residual.shape[1]):
            innovations[:, t, :] = residual[:, t, :] - theta*innovations[:, t-1, :]
        forecast = intercept + sum(c*seq[:, -lag, :] for lag, c in enumerate(coefs, 1))
        forecast += theta*innovations[:, -1, :]
        innovation_scale = np.sqrt(np.mean(innovations**2, axis=1) + 1e-8)
        return np.concatenate([forecast, innovation_scale], axis=1)
