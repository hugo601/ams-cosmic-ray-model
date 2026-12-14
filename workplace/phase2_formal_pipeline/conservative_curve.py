"""Continuous, positive rigidity densities with prescribed integrals per bin."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq


_nodes, _weights = leggauss(64)
_t = (1 + _nodes) / 2
_weights = _weights / 2
_bubble = 4 * _t * (1 - _t)


class ContinuousBins:
    """Correct an independent power law without changing its bin integral.

    The common internal edge flux is the geometric mean of the old one-sided
    limits. fixed_right uses the right limit on both sides of a source join.
    breaks keeps both one-sided limits of that edge for controls. The two
    external edge values and the normalization of a matched tail are preserved.
    Slopes may have kinks. Indices are zero based.
    """
    def __init__(self, lo, hi, mean, slope, left, *, breaks=(), fixed_right=()):
        self.lo, self.hi, mean, self.slope, self.left = (
            np.asarray(v, dtype=float) for v in (lo, hi, mean, slope, left))
        if (self.lo.ndim != 1 or not self.lo.size or
                any(v.shape != self.lo.shape or not np.all(np.isfinite(v))
                    for v in (self.lo, self.hi, mean, self.slope, self.left)) or
                np.any(self.lo <= 0) or np.any(self.hi <= self.lo) or
                np.any(mean <= 0) or np.any(self.left <= 0) or
                not np.array_equal(self.hi[:-1], self.lo[1:])):
            raise ValueError('Continuous reconstruction requires finite, positive contiguous bins')
        if set(breaks) & set(fixed_right):
            raise ValueError('An edge cannot be both fixed-right and a break')
        self.width = self.hi - self.lo
        right = self.left * (self.hi / self.lo)**self.slope
        jump_log = np.log(self.left[1:] / right[:-1])
        edge = self.hi[:-1]
        weight = np.where(np.isin(edge, fixed_right), 1., 0.5)
        smooth = ~np.isin(edge, breaks)
        self.change_lo = np.r_[0., np.where(smooth, (weight - 1.) * jump_log, 0.)]
        self.change_hi = np.r_[np.where(smooth, weight * jump_log, 0.), 0.]

        # Relative bin averages avoid precision loss in dilute bins.
        x = self.lo[:, None] + self.width[:, None] * _t
        normalized = ((self.left / mean)[:, None] * (x / self.lo[:, None])**self.slope[:, None]
                      * np.exp(self.change_lo[:, None] * (1 - _t) + self.change_hi[:, None] * _t))
        weighted = normalized * _weights
        # Increasing the bubble amplitude increases the integral strictly from zero to infinity.
        self.amplitude = np.empty(len(self.lo))
        for i, row in enumerate(weighted):
            def residual(b):
                return np.dot(row, np.exp(b * _bubble)) - 1.

            lower, upper = -1., 1.
            while residual(lower) > 0:
                lower *= 2
            while residual(upper) < 0:
                upper *= 2
            self.amplitude[i] = brentq(residual, lower, upper, xtol=1e-15, rtol=1e-15)

    def value(self, index, rigidity):
        r = np.asarray(rigidity)
        t = (r - self.lo[index]) / self.width[index]
        correction = (self.change_lo[index] * (1 - t) + self.change_hi[index] * t
                      + self.amplitude[index] * 4 * t * (1 - t))
        return self.left[index] * (r / self.lo[index])**self.slope[index] * np.exp(correction)

    def log_slope(self, index, rigidity):
        """Signed logarithmic derivative d ln J_R / d ln R."""
        r = np.asarray(rigidity)
        t = (r - self.lo[index]) / self.width[index]
        derivative = self.change_hi[index] - self.change_lo[index] + 4 * self.amplitude[index] * (1 - 2*t)
        return self.slope[index] + r / self.width[index] * derivative
