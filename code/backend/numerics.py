"""Numerical distributions for clipped Gaussian records plus Laplace noise.

Record replacement privacy: one release per holder, disjoint records.
This module contains no drawing functions or network requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import erf, ndtr
from scipy.stats import norm


def efficacy(k: float | np.ndarray, q: float | np.ndarray):
    k = np.asarray(k, dtype=float)
    q = np.asarray(q, dtype=float)
    A = erf(k / np.sqrt(2))
    B = A - 2 * k * norm.pdf(k) + 2 * k * k * ndtr(-k)
    out = np.divide(
        A * A,
        B + 8 * k * k / q,
        out=np.zeros(np.broadcast_shapes(k.shape, q.shape)),
        where=k != 0,
    )
    return np.where(k == 0, (2 / np.pi) / (1 + 8 / q), out)


@lru_cache(maxsize=4096)
def huber_k(q: float) -> float:
    if not np.isfinite(q) or q <= 0:
        raise ValueError("q must be positive")
    return brentq(
        lambda k: 2 * norm.pdf(k) / k - 2 * ndtr(-k) - 8 / q,
        min(1e-12, q / 32),
        16.0 if q < 1e50 else 40.0,
        xtol=min(1e-13, q * 1e-10),
    )


def gaussian_bins(k: float, mu: float, M: int):
    if k <= 0 or M < 2 or M % 2:
        raise ValueError("Positive k and even M required")
    mid = (-1 + (np.arange(M) + 0.5) * 2 / M) * k
    boundaries = np.r_[-np.inf, mid, np.inf]
    c = ndtr(boundaries - mu)
    p = np.diff(c)
    dp = np.diff(-norm.pdf(boundaries - mu))
    return p, dp


def repeated_pmf(p, n: int):
    length = n * (len(p) - 1) + 1
    L = next_fast_len(length)
    f = rfft(p, L)
    v = irfft(f**n, L)[:length]
    if v.min() < -1e-11:
        raise ArithmeticError("Substantial negative FFT mass")
    v = np.maximum(v, 0)
    v /= v.sum()
    return v


@dataclass
class Release:
    n: int
    k: float
    epsilon: float
    mu: float
    M: int
    x: np.ndarray
    p: np.ndarray
    dp: np.ndarray
    left: np.ndarray
    right: np.ndarray
    dleft: np.ndarray
    dright: np.ndarray

    @property
    def b(self):
        return 2 / self.epsilon

    @property
    def h(self):
        return 2 / self.M

    def density(self, y):
        y = np.asarray(y, dtype=float)
        j = np.floor((y + self.n) / self.h).astype(int)
        low = y <= -self.n
        high = y >= self.n
        ji = np.clip(j, 0, len(self.x) - 2)
        d = np.clip(y - self.x[ji], 0, self.h)
        f = (
            self.left[ji] * np.exp(-d / self.b)
            + self.right[ji + 1] * np.exp(-(self.h - d) / self.b)
        ) / (2 * self.b)
        f = np.where(
            low,
            self.right[0] * np.exp(np.minimum(0, (y + self.n) / self.b)) / (2 * self.b),
            f,
        )
        f = np.where(
            high,
            self.left[-1]
            * np.exp(np.minimum(0, -(y - self.n) / self.b))
            / (2 * self.b),
            f,
        )
        return f

    def cdf(self, y):
        y = np.asarray(y, dtype=float)
        j = np.floor((np.clip(y, -self.n, self.n) + self.n) / self.h).astype(int)
        ji = np.clip(j, 0, len(self.x) - 2)
        d = np.clip(y - self.x[ji], 0, self.h)
        cs = np.cumsum(self.p)
        out = (
            cs[ji]
            - 0.5 * self.left[ji] * np.exp(-d / self.b)
            + 0.5 * self.right[ji + 1] * np.exp(-(self.h - d) / self.b)
        )
        out = np.where(
            y <= -self.n,
            0.5 * self.right[0] * np.exp(np.minimum(0, (y + self.n) / self.b)),
            out,
        )
        out = np.where(
            y >= self.n,
            1 - 0.5 * self.left[-1] * np.exp(np.minimum(0, -(y - self.n) / self.b)),
            out,
        )
        return np.clip(out, 0, 1)

    def llr(self, y):
        """Symmetric hypotheses -mu versus +mu, with this object at +mu."""
        yc = np.clip(np.asarray(y, dtype=float), -self.n, self.n)
        return np.log(self.density(yc)) - np.log(self.density(-yc))

    def scalar_calibration(self, alpha=0.05):
        lim = self.n + 40 * self.b
        t = -brentq(lambda x: float(self.cdf(x)) - alpha, -lim, lim, xtol=1e-11)
        return {
            "threshold": t,
            "power": float(1 - self.cdf(t)),
            "size": float(self.cdf(-t)),
        }

    def fisher(self):
        """Trapezoidal Fisher integral at mu=0, with analytic tail contributions."""
        if self.mu != 0:
            raise ValueError("Fisher evaluated at mu=0 only")
        f = (self.left + self.right - self.p) / (2 * self.b)
        df = (self.dleft + self.dright - self.dp) / (2 * self.b)
        val = trapezoid(df * df / np.maximum(f, 1e-300), self.x)
        tails = 0.5 * (
            self.dleft[-1] ** 2 / self.left[-1] + self.dright[0] ** 2 / self.right[0]
        )
        return float(val + tails)

    def score(self, y):
        if self.mu != 0:
            raise ValueError("Score evaluated at mu=0 only")
        y = np.asarray(y, dtype=float)
        yc = np.clip(y, -self.n, self.n)
        j = np.floor((yc + self.n) / self.h).astype(int)
        j = np.clip(j, 0, len(self.x) - 2)
        d = np.clip(yc - self.x[j], 0, self.h)
        a = np.exp(-d / self.b)
        b = np.exp(-(self.h - d) / self.b)
        df = self.dleft[j] * a + self.dright[j + 1] * b
        f = self.left[j] * a + self.right[j + 1] * b
        return df / f

    def transformed_pmf(self, Q: int = 16384, transform: str = "llr"):
        """Rounded scalar transform, including the exact continuous-tail atoms.

        Under the symmetric hypotheses transform values are in [-scale,scale].
        Each bin probability is computed through the Laplace-mixture CDF.
        """
        if Q < 2 or Q % 2:
            raise ValueError("Q must be even")
        if transform == "llr":
            f = (self.left + self.right - self.p) / (2 * self.b)
            ell = np.log(f) - np.log(f[::-1])
            scale = float(ell[-1])
            error = float(max(0, -np.min(np.diff(ell))))
            if error > 1e-8:
                raise ArithmeticError(f"LLR not monotone: {error}")
            ell = np.maximum.accumulate(ell)
            targets = scale * (-1 + (np.arange(Q) + 0.5) * 2 / Q)
            y = np.interp(targets, ell, self.x)
        elif transform == "capped":
            scale = float(self.n)
            y = scale * (-1 + (np.arange(Q) + 0.5) * 2 / Q)
        else:
            raise ValueError("Unknown transform")
        p = np.diff(np.r_[0.0, self.cdf(y), 1.0])
        if p.min() < -1e-10:
            raise ArithmeticError("Nonmonotone transformed CDF")
        p = np.maximum(p, 0)
        p /= p.sum()
        return p, scale


def release(
    n: int, k: float, epsilon: float, mu: float = 0.1, M: int = 1024
) -> Release:
    if n < 1 or int(n) != n or epsilon <= 0:
        raise ValueError("Invalid design")
    n = int(n)
    p, dp = gaussian_bins(k, mu, M)
    length = n * M + 1
    L = next_fast_len(length)
    fp = rfft(p, L)
    fd = rfft(dp, L)
    ps = irfft(fp**n, L)[:length]
    ds = irfft(n * (fp ** (n - 1)) * fd, L)[:length]
    if ps.min() < -1e-11:
        raise ArithmeticError("FFT error")
    ps = np.maximum(ps, 0)
    # Remove only cumulative extreme-tail mass below 1e-14 on either side.
    # This prevents FFT roundoff from replacing genuine exponential tails.
    cs = np.cumsum(ps)
    lo = int(np.searchsorted(cs, 1e-14))
    hi = int(np.searchsorted(cs, cs[-1] - 1e-14)) + 1
    ps[:lo] = 0
    ps[hi:] = 0
    ds[:lo] = 0
    ds[hi:] = 0
    normconst = ps.sum()
    ps /= normconst
    ds /= normconst
    # Correct negligible normalization derivative without affecting scale.
    ds -= ps * ds.sum()
    h = 2 / M
    r = np.exp(-h / (2 / epsilon))
    left = lfilter([1.0], [1.0, -r], ps)
    right = lfilter([1.0], [1.0, -r], ps[::-1])[::-1]
    dl = lfilter([1.0], [1.0, -r], ds)
    dr = lfilter([1.0], [1.0, -r], ds[::-1])[::-1]
    return Release(
        n, k, epsilon, mu, M, -n + np.arange(length) * h, ps, ds, left, right, dl, dr
    )


def calibrated_grid(p1: np.ndarray, lo: float, step: float, alpha: float = 0.05):
    """Upper-tail randomized test of a symmetric grid experiment.

    P0 is the reflection of P1. Grid-boundary randomization calibrates the
    discretized experiment, not a claim of exact continuous-distribution size.
    """
    p1 = np.maximum(p1, 0)
    p1 = p1 / p1.sum()
    p0 = p1[::-1]
    tails0 = np.cumsum(p0[::-1])[::-1]
    tails1 = np.cumsum(p1[::-1])[::-1]
    cand = np.flatnonzero(tails0 >= alpha)
    j = int(cand[-1])
    above0 = float(tails0[j + 1]) if j + 1 < len(p0) else 0.0
    above1 = float(tails1[j + 1]) if j + 1 < len(p1) else 0.0
    gamma = float(np.clip((alpha - above0) / p0[j], 0, 1))
    power = above1 + gamma * p1[j]
    # Threshold offset corresponds to spreading interior-bin mass uniformly.
    center = lo + j * step
    threshold = center + step * (0.5 - gamma)
    return {
        "power": float(power),
        "size": float(above0 + gamma * p0[j]),
        "threshold": float(threshold),
        "grid_center": float(center),
        "boundary_randomization": gamma,
        "bin_null_mass": float(p0[j]),
    }


def vector_power(rel: Release, m: int, Q: int = 16384, transform="llr", alpha=0.05):
    if m == 1 and transform == "llr":
        out = rel.scalar_calibration(alpha)
        out["release_threshold"] = out["threshold"]
        out["threshold"] = float(rel.llr(out["threshold"]))
        out["release_transform_scale"] = float(rel.llr(rel.n))
        return out
    p, scale = rel.transformed_pmf(Q, transform)
    summed = repeated_pmf(p, m)
    out = calibrated_grid(summed, -m * scale, 2 * scale / Q, alpha)
    out.update(
        {
            "release_transform_scale": scale,
            "record_grid_M": rel.M,
            "transform_grid_Q": Q,
        }
    )
    return out


def sum_power(
    N: int, m: int, k: float, epsilon: float, mu: float = 0.1, M: int = 1024, alpha=0.05
):
    """Sum of N clipped records plus m Laplace noises, by Fourier inversion.

    The Laplace characteristic function is continuous, not discretized.
    The period includes the entire clipped support and >=~30 noise SDs.
    """
    if m == 1:
        return release(N, k, epsilon, mu, M).scalar_calibration(alpha)
    h = 2 / M
    b = 2 / epsilon
    halfwidth = N + max(45 * b, 30 * b * np.sqrt(m))
    L = next_fast_len(int(np.ceil(2 * halfwidth / h)) + 1)
    if L % 2:
        L = next_fast_len(L + 1)
    p, _ = gaussian_bins(k, mu, M)
    arr = np.zeros(L)
    inds = np.arange(M + 1) - M // 2
    arr[inds % L] = p
    omega = 2 * np.pi * rfftfreq(L, h)
    ft = rfft(arr) ** N * np.exp(-m * np.log1p((b * omega) ** 2))
    dens = np.fft.fftshift(irfft(ft, L)) / h
    x = (np.arange(L) - L // 2) * h
    if dens.min() < -1e-10:
        raise ArithmeticError("Bad Fourier density")
    dens = np.maximum(dens, 0)
    dens /= trapezoid(dens, x)
    cdf = cumulative_trapezoid(dens, x, initial=0)
    cdf /= cdf[-1]
    t = -float(np.interp(alpha, cdf, x))
    power = 1 - float(np.interp(t, x, cdf))
    return {
        "power": power,
        "size": float(np.interp(-t, x, cdf)),
        "threshold": t,
        "endpoint_density": float(max(dens[0], dens[-1])),
    }


def normal_laplace_fisher(n: int, k: float, epsilon: float):
    """Fisher information in the moment-matched normal--Laplace approximation.

    This is NOT the exact clipped-record distribution when n is small.
    """
    from scipy.integrate import quad
    from scipy.special import log_ndtr

    A = erf(k / np.sqrt(2))
    B = A - 2 * k * norm.pdf(k) + 2 * k * k * ndtr(-k)
    sigma = np.sqrt(n * B) / k
    b = 2 / epsilon
    d = n * A / k

    def integrand(y):
        l = -y / b + log_ndtr(y / sigma - sigma / b)
        r = y / b + log_ndtr(-y / sigma - sigma / b)
        s = np.logaddexp(l, r)
        lf = -np.log(2 * b) + sigma * sigma / (2 * b * b) + s
        score = (np.exp(r - s) - np.exp(l - s)) / b
        return np.exp(lf) * score * score

    val = 2 * quad(integrand, 0, 40 * (sigma + b), epsabs=1e-11, epsrel=1e-10)[0]
    return float(d * d * val)
