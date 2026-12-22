# This file is part of scarlet_lite.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

__all__ = ["build_chi2_significance"]

from math import comb, log

import numpy as np
from scipy import special


def _log_gammaincc(a: float, z: np.ndarray) -> np.ndarray:
    """Log of the regularized upper incomplete gamma function ``Q(a, z)``.

    Parameters
    ----------
    a :
        The shape parameter, ``a > 0``.
    z :
        The lower limit(s) of integration, ``z >= 0``.

    Returns
    -------
    log_q :
        ``log(Q(a, z))``, with the same shape as ``z``.

    Notes
    -----
    ``scipy.special.gammaincc`` underflows to zero for ``z`` above a few
    hundred, which would map every sufficiently bright pixel to the same
    saturated significance. Above ``z = 500`` this uses the asymptotic
    expansion
    ``Q(a, z) ~ z**(a-1) exp(-z) / Gamma(a) * sum_m prod_{i<=m}(a-i) / z**m``,
    whose truncation error at ``z >= 500`` is far below double precision for
    any ``a`` of interest here (``a = k/2`` for ``k`` bands).
    """
    z = np.asarray(z, dtype=float)
    out = np.empty(z.shape, dtype=float)
    small = z < 500
    out[small] = np.log(special.gammaincc(a, z[small]))
    zl = z[~small]
    if zl.size:
        series = np.ones_like(zl)
        term = np.ones_like(zl)
        for m in range(1, 8):
            term = term * (a - m) / zl
            series += term
        out[~small] = (a - 1) * np.log(zl) - zl - special.gammaln(a) + np.log(series)
    return out


def _chi2_log_survival(chi2: np.ndarray | float, n_bands: int) -> np.ndarray:
    """Log survival function of the clipped chi-squared coadd under noise.

    Parameters
    ----------
    chi2 :
        The clipped chi-squared coadd value(s); scalar or array.
    n_bands :
        The number of bands combined into ``chi2``.

    Returns
    -------
    log_survival :
        ``log P(C > chi2)`` for pure noise, with the shape of ``chi2``.

    Notes
    -----
    See ``_chi2_to_sigma`` for the derivation of this mixture of ``chi^2_k``
    survival functions weighted by the binomial coefficients ``C(n, k)/2**n``.
    The mixture is evaluated in log space so it stays finite for arbitrarily
    bright pixels; ``chi2_k.sf(x) = Q(k/2, x/2)``.
    """
    z = np.asarray(chi2, dtype=float) / 2
    log_norm = -n_bands * log(2)
    terms = np.stack(
        [log(comb(n_bands, k)) + log_norm + _log_gammaincc(k / 2, z) for k in range(1, n_bands + 1)]
    )
    return special.logsumexp(terms, axis=0)


def _chi2_to_sigma(chi2: np.ndarray | float, n_bands: int) -> np.ndarray:
    """Convert a clipped chi-squared coadd to Gaussian sigma.

    Parameters
    ----------
    chi2 :
        The chi-squared coadd ``sum_b max(w_b, 0)**2`` of per-band
        coefficients standardized to unit noise variance. This can also be
        a single pixel, like the value of a peak, to detect its significance.
    n_bands :
        The number of bands combined into ``chi2``.

    Returns
    -------
    sigma :
        The equivalent Gaussian significance (upper-tail), with the same
        shape as ``chi2``.

    Notes
    -----
    For an unclipped chi-squared coadd with ``n_bands`` degrees of freedom,
    ``scipy.stats.chi2.sf(chi2, n)`` gives the probability that a pure-noise
    pixel exceeds ``chi2``. However, ``_build_significance_map`` clips each
    band's coefficients at zero before squaring to suppress false detections
    from negative structure (wavelet sidelobes, oversubtracted sky, etc).
    This changes the noise distribution: each standardized coeffficent is in
    a Gaussian with mean 0 and unit variance, so in any band a noise pixel is
    clipped to zero with probability 1/2, and the number of bands that
    contribute to the sum is binomially distributed. If ``k`` bands contribute,
    the sum is a ``chi^2_k`` deviate, so the probability that a noise pixel
    exceeds ``chi2`` is the sum over ``k`` of ``chi2_k.sf(chi2)`` weighted by
    the binomial probability ``C(n, k) / 2**n``. That probability is converted
    to an equivalent Gaussian sigma so that thresholds are directly comparable
    to a single-band ``n``-sigma cut.

    Due to divergence for large ``chi2``, instead of using scipy.stats.chi2
    function directly, we calculate in log space (``_chi2_log_survival`` and
    ``scipy.special.ndtri_exp``), so the mapping is strictly monotonic with no
    saturation, however bright the pixel.
    """
    return -special.ndtri_exp(_chi2_log_survival(chi2, n_bands))


def _chi_to_sigma(chi: np.ndarray, n_bands: int) -> np.ndarray:
    """Map a clipped chi coadd plane to Gaussian sigma through a lookup table.

    Parameters
    ----------
    chi :
        The chi coadd ``sqrt(sum_b max(w_b, 0)**2)``; any shape.
    n_bands :
        The number of bands combined into ``chi``.

    Returns
    -------
    sigma :
        ``_chi2_to_sigma(chi**2, n_bands)`` with the shape and dtype of
        ``chi``, evaluated by linear interpolation of a table.

    Notes
    -----
    ``chi -> sigma`` is a smooth, monotonic, one-dimensional function for a
    fixed band count, so evaluating it on a few thousand grid points and
    interpolating is far cheaper than evaluating the survival-function mixture
    per pixel, and accurate to well below 1e-4 sigma. The grid is dense where
    the function has curvature (``chi < 64``) and geometric beyond, where
    ``sigma`` approaches ``chi`` minus a slowly varying offset.
    """
    chi_max = float(np.nanmax(chi)) if chi.size else 1.0
    n_dense = 4096
    dense_max = 64.0
    grid = np.linspace(0.0, dense_max, n_dense + 1)
    table = _chi2_to_sigma(grid**2, n_bands)

    # The dense grid is uniform, so interpolate by direct indexing (a bin
    # search per pixel with np.interp is ~10x slower on a full image).
    invalid = np.isnan(chi)
    t = np.clip(chi, 0, dense_max) * (n_dense / dense_max)
    if invalid.any():
        t[invalid] = 0.0
    idx = t.astype(np.intp)
    np.minimum(idx, n_dense - 1, out=idx)
    frac = t - idx
    sigma = table[idx]
    sigma += frac * (table[idx + 1] - sigma)
    if invalid.any():
        sigma[invalid] = np.nan

    if chi_max > dense_max:
        # Bright pixels are rare; a geometric grid and np.interp are fine here.
        bright = chi > dense_max
        grid_hi = np.geomspace(dense_max, chi_max * 1.01, 513)
        table_hi = _chi2_to_sigma(grid_hi**2, n_bands)
        sigma[bright] = np.interp(chi[bright], grid_hi, table_hi)
    return sigma.astype(chi.dtype, copy=False)


def build_chi2_significance(
    standardized: np.ndarray,
) -> np.ndarray:
    """Coadd standardized single-band planes into a map of Gaussian sigma.

    Parameters
    ----------
    standardized :
        The single-band planes with shape ``(n_bands, Ny, Nx)``, each
        standardized to unit noise variance. These are starlet coefficients
        divided by their per-scale noise std, or an image divided by the
        square root of its variance.

    Returns
    -------
    significance :
        The coadd with shape ``(Ny, Nx)``, in units of Gaussian sigma.

    Notes
    -----
    The standardized single-band planes are clipped at zero before computing
    the chi coadd, to avoid negative contributions. This changes the noise
    distribution of the coadd (see ``_chi2_to_sigma``), which is why the coadd
    is mapped to sigma rather than used directly.
    """
    chi = np.sqrt(np.sum(np.clip(standardized, 0, None) ** 2, axis=0))
    return _chi_to_sigma(chi, standardized.shape[0])


def _build_significance_map(
    detection_image: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Build a per-template detection map from a filtered multiband image.

    Parameters
    ----------
    detection_image :
        The filtered detection planes to search, with shape
        ``(n_templates, n_bands, Ny, Nx)``.
    sigma :
        The noise std of ``detection_image``, shaped to broadcast against it.

    Returns
    -------
    significance_map :
        The detection map with shape ``(n_templates, n_bands + 1, Ny, Nx)``.
        The first ``n_bands`` planes are the standardized single-band planes,
        in units of Gaussian sigma. The last plane is the clipped chi coadd
        ``sqrt(sum_b max(w_b, 0)**2)`` mapped to Gaussian sigma with
        ``_chi_to_sigma``, so every plane is on the same footing and a
        single threshold or contrast applies to all of them.
    """
    n_templates, n_bands, height, width = detection_image.shape

    significance_map = np.zeros((n_templates, n_bands + 1, height, width), dtype=np.float32)
    standardized = detection_image / sigma
    significance_map[:, :n_bands] = standardized
    for i in range(n_templates):
        significance_map[i, n_bands] = build_chi2_significance(standardized[i])
    return significance_map
