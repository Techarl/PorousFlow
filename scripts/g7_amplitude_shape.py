"""Fixed geometry-predicted positive amplitude and a learned unit-drop residual shape."""

import numpy as np
from scipy.linalg import eigh

from g7_scoring import descriptors


class AmplitudeShape:
    """Rank-eight regression for pressure shape, with identical amplitude to the simple log ridge."""

    def __init__(self, cases, simple):
        self.simple = simple
        fixture = simple.fixture
        active = np.stack([c.active for c in cases])
        observed = np.stack(
            [
                c.pressure / fixture.drop(c.pressure) - fixture.unit_profile(c.solid)
                for c in cases
            ]
        )
        weights = simple.training_weights
        support = weights[:, None, None] * active
        support_sum = support.sum(axis=0)
        self.center = (support * observed).sum(axis=0) / np.where(
            support_sum > 0, support_sum, 1
        )
        residual = np.where(active, observed - self.center, 0).reshape(len(cases), -1)
        weighted_residual = np.sqrt(weights)[:, None] * residual
        # Use the sample Gram matrix; storage scales with the number of observed training images.
        k = min(8, len(cases) - 1)
        values, eigenvectors = eigh(
            weighted_residual @ weighted_residual.T, subset_by_index=(len(cases) - k, len(cases) - 1)
        )
        keep = values > max(values.max(), 1) * 1e-12
        self.basis = (eigenvectors[:, keep].T @ weighted_residual) / np.sqrt(values[keep])[
            :, None
        ]
        coeff = residual @ self.basis.T
        x = np.stack([self.features(c) for c in cases])
        self.xmean = np.average(x, weights=weights, axis=0)
        self.xstd = np.sqrt(np.average((x - self.xmean) ** 2, weights=weights, axis=0))
        self.xstd[self.xstd < 1e-12] = 1
        x = (x - self.xmean) / self.xstd
        self.bias = np.average(coeff, weights=weights, axis=0)
        self.weights = np.linalg.solve(
            (x.T * weights) @ x + 10 * np.eye(x.shape[1]), (x.T * weights) @ (coeff - self.bias)
        )

    def features(self, case):
        core = case.solid[self.simple.fixture.core]
        h = self.simple.fixture.height
        if core.shape != (h, h) or h % 8:
            raise ValueError("Expected 8-divisible square core")
        bins = core.reshape(8, h // 8, 8, h // 8).mean((1, 3)).flatten()
        return np.r_[bins, descriptors(case, self.simple.fixture)]

    def predict(self, case):
        fix = self.simple.fixture
        base = fix.unit_profile(case.solid)
        amp = fix.drop(self.simple.predict("geometry_log_ridge_profile", case))
        x = (self.features(case) - self.xmean) / self.xstd
        r = self.center + ((x @ self.weights + self.bias) @ self.basis).reshape(
            base.shape
        )
        r -= r[slice(*fix.outlet_tap)].mean()
        r -= fix.drop(r) * base
        p = np.where(case.active, amp * (base + r), 0)
        np.testing.assert_allclose(fix.drop(p), amp, rtol=1e-10, atol=1e-15)
        return p
