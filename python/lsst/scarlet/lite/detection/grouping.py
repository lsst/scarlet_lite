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

__all__ = ["MAD_TO_SIGMA"]

import numpy as np
from scipy.spatial import cKDTree

from .filters import SIGMA_TO_FWHM
from .graph import _build_pairs, _clique_cover, _link_fractions
from .schema import COMPONENT_DTYPE, DETECTION_DTYPE, PAIR_DTYPE, POSITION_DTYPE

MAD_TO_SIGMA = 1.4826


def _get_plane_flags(candidates: np.ndarray, n_bands: int) -> np.ndarray:
    """Use one bit per plane ``(band, template)`` for each candidate.

    Parameters
    ----------
    candidates :
        Structured array of candidates with dtype `CANDIDATE_DTYPE`.
    n_bands :
        The number of single-band planes (the chi plane is ``band ==
        n_bands``).

    Returns
    -------
    flags :
        ``1 << plane`` for each candidate, where
        ``plane = template * (n_bands + 1) + band``.

    Raises
    ------
    ValueError
        Raised if there are more than 63 planes.
    """
    n_planes = int(candidates["template"].max() + 1) * (n_bands + 1) if len(candidates) else 0
    if n_planes > 63:
        raise ValueError(f"plane_flags supports at most 63 planes, got {n_planes}")
    plane = candidates["template"] * (n_bands + 1) + candidates["band"]
    return np.left_shift(np.int64(1), plane.astype(np.int64))


def _collapse_positions(candidates: np.ndarray, n_bands: int) -> np.ndarray:
    """Collapse candidates to unique positions, filling their ``position``.

    Parameters
    ----------
    candidates :
        Structured array of candidates with dtype `CANDIDATE_DTYPE`. The
        ``position`` field is filled in place.
    n_bands :
        The number of single-band planes.

    Returns
    -------
    positions :
        The unique positions with dtype `POSITION_DTYPE`, sorted by
        ``(y, x)``. The grouping fields are left for ``_group_peaks``.

    Notes
    -----
    Everything here is a grouped reduction over the candidates, done with
    ``np.ufunc.at`` and one lexsort rather than a loop over positions, so
    the cost is linear in the number of candidates.
    """
    # Group candidates and collapse them  by their unique positions
    yx = np.column_stack([candidates["y"], candidates["x"]])
    unique_yx, inverse, counts = np.unique(yx, axis=0, return_inverse=True, return_counts=True)
    inverse = np.asarray(inverse).ravel()
    n = len(unique_yx)
    candidates["position"] = inverse

    positions = np.zeros(n, dtype=POSITION_DTYPE)
    positions["y"] = unique_yx[:, 0]
    positions["x"] = unique_yx[:, 1]
    positions["n_candidates"] = counts
    positions["peak"] = -1

    # Fill the bit flags for each position, one bit per band and template.
    band_flags = np.zeros(n, dtype=np.int64)
    np.bitwise_or.at(band_flags, inverse, np.left_shift(np.int64(1), candidates["band"].astype(np.int64)))
    template_flags = np.zeros(n, dtype=np.int64)
    np.bitwise_or.at(
        template_flags, inverse, np.left_shift(np.int64(1), candidates["template"].astype(np.int64))
    )
    plane_flags = np.zeros(n, dtype=np.int64)
    np.bitwise_or.at(plane_flags, inverse, _get_plane_flags(candidates, n_bands))
    positions["band_flags"] = band_flags
    positions["template_flags"] = template_flags
    positions["plane_flags"] = plane_flags

    # Fill the brightest candidate's template and peak_sigma for each position.
    template = np.full(n, np.iinfo(int).max, dtype=int)
    np.minimum.at(template, inverse, candidates["template"])
    positions["template"] = template
    peak_sigma = np.full(n, -np.inf)
    np.maximum.at(peak_sigma, inverse, candidates["flux"])
    positions["peak_sigma"] = peak_sigma

    # flux is the brightest candidate at the first template of each position:
    # sort by (position, template, -flux) and take the first row per position.
    order = np.lexsort((-candidates["flux"], candidates["template"], inverse))
    sorted_inverse = inverse[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_inverse[1:] != sorted_inverse[:-1]
    positions["flux"][sorted_inverse[first]] = candidates["flux"][order][first]
    return positions


def _clique_median(values: np.ndarray, cliques: np.ndarray, n_cliques: int) -> np.ndarray:
    """Median of ``values`` within each clique.

    Parameters
    ----------
    values :
        The values.
    cliques :
        The clique of each value.
    n_cliques :
        The number of cliques.

    Returns
    -------
    median :
        The median of each clique, NaN for an empty clique.
    """
    # Sort by clique first, then by value, so the values of each clique
    # form one contiguous sorted run.
    ordered = values[np.lexsort((values, cliques))].astype(float)
    counts = np.bincount(cliques, minlength=n_cliques)
    # The offset in `ordered` where each clique's run begins.
    starts = np.cumsum(counts) - counts
    median = np.full(n_cliques, np.nan)
    has = counts > 0
    # The two middle elements of each run. For an odd count they are the
    # same element, so averaging them is the usual median either way.
    lower = starts[has] + (counts[has] - 1) // 2
    upper = starts[has] + counts[has] // 2
    median[has] = 0.5 * (ordered[lower] + ordered[upper])
    return median


def _unambiguous_members(positions: np.ndarray, n_peaks: int) -> tuple[np.ndarray, np.ndarray]:
    """Select the positions that describe each peak.

    Parameters
    ----------
    positions :
        The positions with ``peak`` and ``ambiguous`` filled.
    n_peaks :
        The number of peaks.

    Returns
    -------
    is_representative :
        `True` for the unambiguous positions, and for every position of a
        peak that has no unambiguous position. That only happens when the
        search for a minimum cover was capped (see ``_cover_component``).
    fallback :
        `True` for each peak that has no unambiguous position.
    """
    peak = positions["peak"]
    clear = ~positions["ambiguous"]
    # Peaks that have no clear positions get a fallback.
    fallback = np.bincount(peak[clear], minlength=n_peaks) == 0
    return clear | fallback[peak], fallback


def _locate_peaks(
    positions: np.ndarray,
    candidates: np.ndarray,
    is_representative: np.ndarray,
    n_peaks: int,
    psf_fwhm: np.ndarray,
) -> np.ndarray:
    """Choose the position that locates each peak.

    Parameters
    ----------
    positions :
        The positions with ``peak`` filled.
    candidates :
        The candidates with ``position`` filled.
    is_representative :
        Boolean mask with one entry per position, `True` where the position
        represents its peak and may be chosen as its location (see
        ``_unambiguous_members``).
    n_peaks :
        The number of peaks.
    psf_fwhm :
        The PSF FWHM of each single band, in pixels.

    Returns
    -------
    location :
        The index of the chosen position for each peak.

    Notes
    -----
    The chosen position is the one closest to the median ``x`` and ``y`` of
    the peak's candidates, so a position counts once per candidate. Ties go to
    the first template, then the smallest PSF FWHM among the bands of the
    position's candidates in that template (the chi^2 plane ranks last), then
    the lowest position index.
    """
    position_of = candidates["position"]
    # Work at the candidate level so a position detected in several planes
    # pulls the median toward itself once per plane.
    keep = is_representative[position_of]
    candidate_peak = positions["peak"][position_of[keep]]
    median_y = _clique_median(candidates["y"][keep], candidate_peak, n_peaks)
    median_x = _clique_median(candidates["x"][keep], candidate_peak, n_peaks)

    # A position's template is the first of its candidates, so this selects
    # the candidates in that template.
    finest = candidates["template"] == positions["template"][position_of]
    # Map a candidate's band to its PSF FWHM. The chi^2 plane is band index
    # n_bands and maps to inf, so it ranks after every single band.
    band_rank = np.append(psf_fwhm, np.inf)
    # The smallest PSF FWHM among the first-template candidates of each
    # position.
    finest_fwhm = np.full(len(positions), np.inf)
    np.minimum.at(finest_fwhm, position_of[finest], band_rank[candidates["band"][finest]])

    index = np.flatnonzero(is_representative)
    peak = positions["peak"][index]
    # The medians are multiples of 0.5, so distances that tie compare equal.
    distance2 = (positions["y"][index] - median_y[peak]) ** 2 + (positions["x"][index] - median_x[peak]) ** 2
    # lexsort uses its last key first: group by peak, then the tie breakers
    # in the order listed in the Notes.
    order = np.lexsort((index, finest_fwhm[index], positions["template"][index], distance2, peak))
    # The first row of each peak's run is its chosen position. Every peak
    # has at least one row because _unambiguous_members never leaves a peak
    # without a usable position.
    sorted_peak = peak[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_peak[1:] != sorted_peak[:-1]
    location = np.empty(n_peaks, dtype=int)
    location[sorted_peak[first]] = index[order][first]
    return location


def _update_nearest_distance(peaks: np.ndarray, psf_fwhm: np.ndarray) -> None:
    """Fill the distance from each peak to its nearest neighbor.

    Parameters
    ----------
    peaks :
        The detections with dtype `DETECTION_DTYPE`. The
        ``nearest_distance`` and ``nearest_distance_fwhm`` fields are filled
        in place.
    psf_fwhm :
        The PSF FWHM of each single band, in pixels.
    """
    nearest = np.full(len(peaks), np.inf)
    if len(peaks) > 1:
        yx = np.column_stack([peaks["y"], peaks["x"]]).astype(float)
        nearest = cKDTree(yx).query(yx, k=2)[0][:, 1]
    # The chi^2 plane takes the widest band's PSF.
    plane_fwhm = np.append(psf_fwhm, psf_fwhm.max())
    detected = (peaks["band_flags"][:, None] >> np.arange(len(plane_fwhm))) & 1 > 0
    min_fwhm = np.where(detected, plane_fwhm, np.inf).min(axis=1)
    # An added saturated peak was not detected in any band.
    min_fwhm[~detected.any(axis=1)] = psf_fwhm.min()
    peaks["nearest_distance"] = nearest
    peaks["nearest_distance_fwhm"] = nearest / min_fwhm


def _fill_position_errors(
    peaks: np.ndarray,
    positions: np.ndarray,
    candidates: np.ndarray,
    is_representative: np.ndarray,
    psf_fwhm: np.ndarray,
    kernel_fwhm: np.ndarray,
) -> None:
    """Fill the position error fields of each peak.

    Parameters
    ----------
    peaks :
        The detections with ``y``, ``x`` and ``band_flags`` set. The error
        fields are filled in place.
    positions :
        The positions with ``peak`` filled.
    candidates :
        The candidates with ``position`` filled.
    is_representative :
        Boolean mask with one entry per position, `True` where the position
        represents its peak (see ``_unambiguous_members``).
    psf_fwhm :
        The PSF FWHM of each single band, in pixels.
    kernel_fwhm :
        The FWHM in pixels of a point source in each plane, with shape
        ``(n_templates, n_bands)``.

    Notes
    -----
    Every term is computed over the candidates of the representative
    positions. The statistical error of a candidate is its ``kernel_fwhm``
    over ``2.355 * significance``. Templates within a
    band are not independent, so each band contributes its best candidate and
    the bands are combined by inverse variance. The chi^2 plane is a
    combination of the bands and is used only for a peak with no single-band
    candidate. The provisional error is the largest of the statistical error,
    the robust scatter, and the ``1 / sqrt(12)`` quantization floor.
    """
    n_peaks = len(peaks)
    n_bands = len(psf_fwhm)
    position_of = candidates["position"]
    keep = is_representative[position_of]
    peak = positions["peak"][position_of[keep]]
    band = candidates["band"][keep]
    template = candidates["template"][keep]
    y = candidates["y"][keep].astype(float)
    x = candidates["x"][keep].astype(float)
    # The chi^2 plane takes the widest band's kernel.
    plane_width = np.concatenate([kernel_fwhm, kernel_fwhm.max(axis=1, keepdims=True)], axis=1)

    width = plane_width[template, band]
    sigma = width / (SIGMA_TO_FWHM * candidates["flux"][keep])
    best = np.full((n_peaks, n_bands + 1), np.inf)
    np.minimum.at(best, (peak, band), sigma)
    inverse_variance = np.sum(best[:, :n_bands] ** -2.0, axis=1)
    stat = best[:, n_bands].copy()
    has_band = inverse_variance > 0
    stat[has_band] = inverse_variance[has_band] ** -0.5
    peaks["stat_err_y"] = stat
    peaks["stat_err_x"] = stat

    count = np.bincount(peak, minlength=n_peaks)
    dy = y - peaks["y"][peak]
    dx = x - peaks["x"][peak]
    peaks["moment_yy"] = np.bincount(peak, weights=dy * dy, minlength=n_peaks) / count
    peaks["moment_xx"] = np.bincount(peak, weights=dx * dx, minlength=n_peaks) / count
    peaks["moment_xy"] = np.bincount(peak, weights=dx * dy, minlength=n_peaks) / count

    for axis, values in (("y", y), ("x", x)):
        median = _clique_median(values, peak, n_peaks)
        scatter = MAD_TO_SIGMA * _clique_median(np.abs(values - median[peak]), peak, n_peaks)
        scatter[count < 3] = np.nan
        peaks[f"scatter_{axis}"] = scatter
        # fmax ignores the NaN scatter of a peak with too few candidates.
        peaks[f"err_{axis}"] = np.fmax(np.fmax(stat, scatter), 1 / np.sqrt(12))

    _update_nearest_distance(peaks, psf_fwhm)


def _build_detections(
    positions: np.ndarray,
    candidates: np.ndarray,
    components: np.ndarray,
    psf_fwhm: np.ndarray,
    kernel_fwhm: np.ndarray,
) -> np.ndarray:
    """Reduce grouped positions to one detection record per peak.

    Parameters
    ----------
    positions :
        The positions with the grouping fields filled by ``_group_peaks``.
    candidates :
        The candidates with ``position`` filled.
    components :
        The components from ``_clique_cover``.
    psf_fwhm :
        The PSF FWHM of each single band, in pixels.
    kernel_fwhm :
        Passed to ``_fill_position_errors``.

    Returns
    -------
    peaks :
        The detections with dtype `DETECTION_DTYPE`. The location and
        ``flux`` come from the position chosen by ``_locate_peaks``;
        ``template``, ``peak_sigma`` and the flags are reductions over the
        unambiguous positions (all positions for a peak with none), while the
        counts include every position.
    """
    n_peaks = int(positions["peak"].max()) + 1 if len(positions) else 0
    peaks = np.zeros(n_peaks, dtype=DETECTION_DTYPE)
    if n_peaks == 0:
        return peaks
    peak_of = positions["peak"]
    # To determine the location of a peak we only use positions that are
    # unambiguously contained in its clique.
    is_representative, fallback = _unambiguous_members(positions, n_peaks)
    location = _locate_peaks(positions, candidates, is_representative, n_peaks, psf_fwhm)
    members = positions[is_representative]
    member_peak = peak_of[is_representative]

    peaks["y"] = positions["y"][location]
    peaks["x"] = positions["x"][location]
    peaks["flux"] = positions["flux"][location]
    template = np.full(n_peaks, np.iinfo(int).max, dtype=int)
    np.minimum.at(template, member_peak, members["template"])
    peaks["template"] = template
    peak_sigma = np.full(n_peaks, -np.inf)
    np.maximum.at(peak_sigma, member_peak, members["peak_sigma"])
    peaks["peak_sigma"] = peak_sigma
    band_flags = np.zeros(n_peaks, dtype=np.int64)
    np.bitwise_or.at(band_flags, member_peak, members["band_flags"].astype(np.int64))
    peaks["band_flags"] = band_flags
    template_flags = np.zeros(n_peaks, dtype=np.int64)
    np.bitwise_or.at(template_flags, member_peak, members["template_flags"].astype(np.int64))
    peaks["template_flags"] = template_flags

    peaks["n_candidates"] = np.bincount(peak_of, weights=positions["n_candidates"], minlength=n_peaks)
    peaks["n_positions"] = np.bincount(peak_of, minlength=n_peaks)
    peaks["n_ambiguous"] = np.bincount(peak_of, weights=positions["ambiguous"], minlength=n_peaks)
    peaks["location_fallback"] = fallback
    peaks["search_capped"] = components["cap_hit"][positions["component"][location]]
    _fill_position_errors(peaks, positions, candidates, is_representative, psf_fwhm, kernel_fwhm)
    return peaks


def _group_peaks(
    candidates: np.ndarray,
    n_bands: int,
    psf_fwhm: np.ndarray,
    link_radius: np.ndarray,
    kernel_fwhm: np.ndarray,
    radius_rule: str = "min",
    search_cap: int = 100_000,
    count_covers: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collapse candidates to positions and group positions into detections.

    Parameters
    ----------
    candidates :
        Structured array of candidates with dtype `CANDIDATE_DTYPE`. The
        ``position`` field is filled in place.
    n_bands :
        The number of single-band planes.
    psf_fwhm :
        The PSF FWHM of each single band, in pixels.
    link_radius :
        Passed to ``_build_pairs``.
    kernel_fwhm :
        Passed to ``_fill_position_errors``.
    radius_rule :
        Passed to ``_build_pairs``.
    search_cap :
        Passed to ``_clique_cover``.
    count_covers :
        Passed to ``_clique_cover``.

    Returns
    -------
    positions :
        The unique positions with dtype `POSITION_DTYPE`.
    peaks :
        The detections with dtype `DETECTION_DTYPE`.
    pairs :
        The position pairs with dtype `PAIR_DTYPE`.
    components :
        The connected components of the position graph with dtype
        `COMPONENT_DTYPE`.
    """
    if len(candidates) == 0:
        return (
            np.empty(0, dtype=POSITION_DTYPE),
            np.empty(0, dtype=DETECTION_DTYPE),
            np.empty(0, dtype=PAIR_DTYPE),
            np.empty(0, dtype=COMPONENT_DTYPE),
        )
    positions = _collapse_positions(candidates, n_bands)
    pairs = _build_pairs(positions, link_radius, radius_rule)
    linked = pairs[pairs["linked"]]
    edges = np.column_stack([linked["i"], linked["j"]])
    peak, component, components = _clique_cover(positions["plane_flags"], edges, search_cap, count_covers)
    positions["peak"] = peak
    positions["component"] = component
    n_linked, ambiguous, max_fraction, max_peak = _link_fractions(peak, edges, int(peak.max()) + 1)
    positions["n_linked"] = n_linked
    positions["ambiguous"] = ambiguous
    positions["max_linked_fraction"] = max_fraction
    positions["max_linked_peak"] = max_peak
    peaks = _build_detections(positions, candidates, components, psf_fwhm, kernel_fwhm)
    return positions, peaks, pairs, components
