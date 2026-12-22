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

__all__ = [
    "SIGMA_TO_FWHM",
    "build_compensated_gaussians",
    "build_detection_starlets",
    "starlet_kernel_fwhm",
    "starlet_link_radius",
]

from typing import Sequence

import numpy as np
from scipy.ndimage import convolve1d

from ..wavelet import multiband_starlet_transform, starlet_transform

SIGMA_TO_FWHM = 2 * np.sqrt(2 * np.log(2))


def _starlet_scale_factors(scales: int, generation: int = 2) -> np.ndarray:
    """Sum of squared effective-kernel weights at each starlet scale.

    Parameters
    ----------
    scales :
        The number of wavelet scales. The result has ``scales + 1`` entries
        to account for the coarse scale.
    generation :
        The generation of the starlet transform, either ``1`` or ``2``.

    Returns
    -------
    factors :
        The factor ``F_j = sum(K_j**2)`` for each scale, where ``K_j`` is the
        effective a trous kernel. White noise of variance ``v`` transforms to
        coefficients of variance ``F_j * v`` at scale ``j``.

    Notes
    -----
    Because starlets change the scale of the data, we have to change the
    scale of the variance by a related factor in order to properly calculate
    the significance of detections. This algorithm computes the sum of squared
    effective-kernel weights at each starlet scale.

    The factors are read off a delta image transformed through the same fast
    a trous transform, so they match its generation and boundary handling.
    """
    size = 2 ** (scales + 3) + 1
    delta = np.zeros((size, size))
    delta[size // 2, size // 2] = 1.0
    coeffs = starlet_transform(delta, scales=scales, generation=generation)
    return np.sum(coeffs**2, axis=(1, 2))


def _squared_difference_terms(narrow: np.ndarray, wide: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Separable terms of the square of a difference of two separable kernels.

    These are the `terms` input to `_convolve_separable_terms`, accounting
    for the cross correletion between the narrow and wide kernels in a
    compensated filter.

    Parameters
    ----------
    narrow, wide :
        Odd-length, centred 1D kernels, with ``wide`` at least as long as
        ``narrow``. The 2D kernel is
        ``K = outer(narrow, narrow) - outer(wide, wide)``.

    Returns
    -------
    terms :
        The three ``(weight, u)`` pairs, with ``u`` an odd-length, centred 1D
        kernel, such that ``K**2 = sum(weight * outer(u, u))``.

    Notes
    -----
    Uncorrelated noise of variance ``v`` filtered by ``K`` has variance
    ``K**2 conv v``. The two smoothed images that are subtracted share their
    noise, so this is not the sum of their separately propagated variances:
    the cross term ``-2 * outer(narrow * wide, narrow * wide)`` is needed.
    """

    def trim(kernel):
        nonzero = np.flatnonzero(kernel)
        half = max(kernel.size // 2 - nonzero[0], nonzero[-1] - kernel.size // 2)
        return kernel[kernel.size // 2 - half : kernel.size // 2 + half + 1]

    narrow = np.pad(narrow, (wide.size - narrow.size) // 2)
    return [(1.0, trim(narrow**2)), (-2.0, trim(narrow * wide)), (1.0, trim(wide**2))]


def _convolve_separable_terms(image: np.ndarray, terms: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Convolve an image with a kernel given as a sum of separable terms.

    Parameters
    ----------
    image :
        The 2D image to convolve. Pixels beyond the edge are zero.
    terms :
        The ``(weight, u)`` pairs of the kernel ``sum(weight * outer(u, u))``.

    Returns
    -------
    result :
        The convolved image, in double precision.
    """
    result = np.zeros(image.shape)
    for weight, kernel in terms:
        rows = convolve1d(image, kernel, axis=1, mode="constant")
        result += weight * convolve1d(rows, kernel, axis=0, mode="constant")
    return result


def _squared_starlet_kernel_terms(scales: int, generation: int = 2) -> list[list[tuple[float, np.ndarray]]]:
    """Separable terms of the squared effective kernel at each starlet scale.

    Parameters
    ----------
    scales :
        The number of wavelet scales. The result has ``scales + 1`` entries
        to account for the coarse scale.
    generation :
        The generation of the starlet transform, either ``1`` or ``2``.

    Returns
    -------
    terms :
        For each scale ``j``, a list of ``(weight, u)`` pairs with ``u`` an
        odd-length, centred 1D kernel, such that
        ``K_j**2 = sum(weight * outer(u, u))``.

    Notes
    -----
    The transform smooths with the separable B3 spline ``h_j`` (dilated by
    ``2**j``), so the smoothing kernel at scale ``j`` is ``outer(g_j, g_j)``
    with ``g_0`` a delta and ``g_{j+1} = g_j * h_j``. The wavelet kernel is
    ``K_j = outer(g_j, g_j) - outer(a_j, a_j)``, where ``a_j`` is
    ``g_{j+1} * h_j`` for the second generation and ``g_{j+1}`` for the
    first. Its square expands into three separable terms, and the coarse
    scale ``K_J = outer(g_J, g_J)`` into one.
    """
    h1d = np.array([1.0 / 16, 1.0 / 4, 3.0 / 8, 1.0 / 4, 1.0 / 16])

    def dilated(j):
        kernel = np.zeros(4 * 2**j + 1)
        kernel[:: 2**j] = h1d
        return kernel

    terms = []
    g = np.ones(1)
    for j in range(scales):
        g_next = np.convolve(g, dilated(j))
        a = np.convolve(g_next, dilated(j)) if generation == 2 else g_next
        terms.append(_squared_difference_terms(g, a))
        g = g_next
    terms.append([(1.0, g**2)])
    return terms


def _convolve_squared_starlet_kernels(variance: np.ndarray, scales: int, generation: int = 2) -> np.ndarray:
    """Convolve a variance plane with the squared starlet kernel at each scale.

    Parameters
    ----------
    variance :
        The 2D per-pixel variance. Non-finite pixels contribute no variance.
    scales :
        The number of wavelet scales.
    generation :
        The generation of the starlet transform, either ``1`` or ``2``.

    Returns
    -------
    coefficient_variance :
        The variance of the starlet coefficients, with shape
        ``(scales + 1, Ny, Nx)``.

    Notes
    -----
    Pixels beyond the image edge are zero, as in the transform itself.
    """
    variance = np.nan_to_num(np.asarray(variance, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    result = np.zeros((scales + 1,) + variance.shape)
    for j, scale_terms in enumerate(_squared_starlet_kernel_terms(scales, generation)):
        result[j] = _convolve_separable_terms(variance, scale_terms)
    # The terms cancel to within rounding where the variance is near zero.
    return np.maximum(result, 0)


def _check_detection_inputs(images: np.ndarray, variance: np.ndarray, variance_mode: str) -> None:
    """Validate the inputs shared by the detection image builders.

    Parameters
    ----------
    images :
        The multiband image.
    variance :
        The per-pixel variance.
    variance_mode :
        How ``variance`` is reduced to a noise.

    Raises
    ------
    ValueError
        Raised if ``images`` and ``variance`` differ in shape, if ``images`` is
        not 3D, or if ``variance_mode`` is not ``"median"`` or ``"pixel"``.
    """
    if images.shape != variance.shape:
        raise ValueError("images and variance must have the same shape")
    if images.ndim != 3:
        raise ValueError("images and variance must be 3D (bands, Ny, Nx)")
    if variance_mode not in ("median", "pixel"):
        raise ValueError(f"variance_mode must be 'median' or 'pixel', not {variance_mode!r}")


def build_detection_starlets(
    images: np.ndarray,
    variance: np.ndarray,
    scales: int = 3,
    generation: int = 2,
    variance_mode: str = "median",
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a multiband image and estimate its per-scale noise.

    Parameters
    ----------
    images :
        The multiband image with shape ``(n_bands, Ny, Nx)``.
    variance :
        The per-pixel variance, with the same shape as ``images``.
    scales :
        The maximum number of wavelet scales to use.
    generation :
        The generation of the starlet transform, either ``1`` or ``2``.
    variance_mode :
        How ``variance`` is reduced to a coefficient noise. ``"median"`` takes
        one value per band, ``"pixel"`` propagates the variance plane through
        the transform pixel by pixel.

    Returns
    -------
    starlets :
        The multiband starlet coefficients with shape
        ``(scales + 1, n_bands, Ny, Nx)``.
    sigma :
        The coefficient noise std at each scale and band, shaped to broadcast
        against ``starlets``: ``(scales + 1, n_bands, 1, 1)`` for
        ``variance_mode="median"`` and ``(scales + 1, n_bands, Ny, Nx)`` for
        ``variance_mode="pixel"``.

    Raises
    ------
    ValueError
        Raised if ``images`` and ``variance`` differ in shape, if ``images`` is
        not 3D, or if ``variance_mode`` is not one of the two allowed values.

    Notes
    -----
    With ``variance_mode="median"`` the coefficient noise is
    ``sigma_{j,b} = sqrt(F_j * nanmedian(var_b))``, where ``F_j`` is the
    per-scale factor from ``_starlet_scale_factors``. This treats the noise as
    stationary within a band.

    With ``"pixel"`` it is the exact coefficient noise of uncorrelated pixels,
    ``sigma_{j,b} = sqrt(K_j**2 conv var_b)`` with ``K_j`` the effective kernel
    at scale ``j``, at the memory cost of a ``sigma`` as large as
    ``starlets``.
    """
    _check_detection_inputs(images, variance, variance_mode)

    starlets = multiband_starlet_transform(images, scales=scales, generation=generation)
    # The transform caps the scale count at the image size, so read the
    # realized number of scales back off the coefficients.
    realized_scales = starlets.shape[0] - 1
    if variance_mode == "median":
        factors = _starlet_scale_factors(realized_scales, generation=generation)
        band_variance = np.nanmedian(variance, axis=(1, 2))[:, None, None]
        sigma = np.sqrt(factors[:, None, None, None] * band_variance[None]).astype(starlets.dtype)
        return starlets, sigma

    sigma = np.empty(starlets.shape, dtype=starlets.dtype)
    for b, band_variance in enumerate(variance):
        sigma[:, b] = np.sqrt(_convolve_squared_starlet_kernels(band_variance, realized_scales, generation))
    # No variance anywhere under the kernel means the coefficient carries no
    # information
    sigma[sigma == 0] = np.inf
    return starlets, sigma


def build_compensated_gaussians(
    images: np.ndarray,
    variance: np.ndarray,
    psf_sigma: float | Sequence[float],
    truncate: float = 3.5,
    variance_mode: str = "median",
) -> tuple[np.ndarray, np.ndarray]:
    """Filter a multiband image with a compensated Gaussian and get its noise.

    Parameters
    ----------
    images :
        The multiband image with shape ``(n_bands, Ny, Nx)``.
    variance :
        The per-pixel variance, with the same shape as ``images``.
    psf_sigma :
        The Gaussian sigma of the PSF in pixels, either one value for every
        band or one per band.
    truncate :
        The half width of the sampled Gaussian kernel, in units of its sigma.
    variance_mode :
        How ``variance`` is reduced to a noise. ``"median"`` takes one value
        per band, ``"pixel"`` propagates the variance plane through the filter
        pixel by pixel.

    Returns
    -------
    filtered :
        The filtered image with shape ``(1, n_bands, Ny, Nx)``. The leading
        axis is the single template that `detect_peaks` expects.
    sigma :
        The noise std of ``filtered``, shaped to broadcast against it:
        ``(1, n_bands, 1, 1)`` for ``variance_mode="median"`` and
        ``(1, n_bands, Ny, Nx)`` for ``variance_mode="pixel"``.

    Raises
    ------
    ValueError
        Raised if ``images`` and ``variance`` differ in shape, if ``images`` is
        not 3D, if ``variance_mode`` is not one of the two allowed values, or
        if ``psf_sigma`` is a sequence without one value per band.

    Notes
    -----
    Each band is smoothed with a Gaussian ``G`` of its PSF width, and the
    result smoothed with ``G`` again is subtracted from it. The filter
    ``G - G conv G`` sums to zero, so like a starlet scale it is insensitive
    to a flat background, but its width is matched to the PSF rather than to
    a power of two. Pixels beyond the image edge are zero, as in the starlet
    transform.

    The noise is that of uncorrelated pixels; see
    ``_squared_difference_terms``. With ``variance_mode="median"`` it is
    ``sqrt(sum(K**2) * nanmedian(var_b))`` with ``K`` the filter, which treats
    the noise as stationary within a band.
    """
    _check_detection_inputs(images, variance, variance_mode)
    band_sigma = np.asarray(psf_sigma, dtype=float)
    if band_sigma.ndim == 0:
        band_sigma = np.full(len(images), float(band_sigma))
    elif band_sigma.shape != (len(images),):
        raise ValueError(f"psf_sigma must be a scalar or have one value per band, got {band_sigma.shape}")

    def smooth(image, kernel):
        rows = convolve1d(image, kernel, axis=1, mode="constant")
        return convolve1d(rows, kernel, axis=0, mode="constant")

    filtered = np.empty((1,) + images.shape, dtype=images.dtype)
    sigma_shape = images.shape if variance_mode == "pixel" else (len(images), 1, 1)
    sigma = np.empty((1,) + sigma_shape, dtype=images.dtype)
    for b, (image, band_variance) in enumerate(zip(images, variance)):
        # Build the 1D Gaussian.
        half = max(int(truncate * band_sigma[b] + 0.5), 1)
        narrow = np.exp(-0.5 * (np.arange(-half, half + 1) / band_sigma[b]) ** 2)
        narrow /= narrow.sum()
        # Filter the image.
        once = smooth(image, narrow)
        filtered[0, b] = once - smooth(once, narrow)

        # Calculate the terms needed to describe K^2 as separate pieces.
        # K^2 is a dense matrix but it is separable into three parts:
        # - narrow (inner) squared
        # - wide (outer) squared
        # - narrow*wide
        terms = _squared_difference_terms(narrow, np.convolve(narrow, narrow))
        if variance_mode == "median":
            factor = sum(weight * kernel.sum() ** 2 for weight, kernel in terms)
            sigma[0, b] = np.sqrt(factor * np.nanmedian(band_variance))
        else:
            clean = np.nan_to_num(
                np.asarray(band_variance, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            # The terms cancel to within rounding where the variance is near
            # zero.
            sigma[0, b] = np.sqrt(np.maximum(_convolve_separable_terms(clean, terms), 0))
    if variance_mode == "pixel":
        # No variance anywhere under the kernel means the pixel carries no
        # information
        sigma[sigma == 0] = np.inf
    return filtered, sigma


def starlet_link_radius(scale: int | np.ndarray, psf_fwhm: float) -> float | np.ndarray:
    """Linking radius for a position at a given starlet scale.

    Parameters
    ----------
    scale :
        The absolute starlet scale of the position (scalar or array).
    psf_fwhm :
        The PSF FWHM in pixels, used as a floor at the finest scales.

    Returns
    -------
    radius :
        The radius in pixels, ``max(psf_fwhm, 2**scale)``.
    """
    return np.maximum(psf_fwhm, 2.0 ** np.asarray(scale, dtype=float))


def starlet_kernel_fwhm(psf_fwhm: float | np.ndarray, scale: int | np.ndarray) -> float | np.ndarray:
    """Effective FWHM of a point source at a starlet scale.

    Parameters
    ----------
    psf_fwhm :
        The PSF FWHM in pixels (scalar or array).
    scale :
        The absolute starlet scale (scalar or array).

    Returns
    -------
    fwhm :
        The FWHM in pixels of the PSF convolved with the smoothing kernel that
        precedes ``scale``.

    Notes
    -----
    Scale ``j`` is the difference between the image smoothed ``j`` times and
    its further smoothing. Pass ``i`` of the B3 spline has a variance of
    ``4**i`` per axis, so the smoothing before scale ``j`` has a variance of
    ``(4**j - 1) / 3``. Both kernels are treated as Gaussians and added in
    quadrature.
    """
    kernel_variance = (4.0 ** np.asarray(scale, dtype=float) - 1) / 3
    return np.sqrt(np.asarray(psf_fwhm, dtype=float) ** 2 + SIGMA_TO_FWHM**2 * kernel_variance)
