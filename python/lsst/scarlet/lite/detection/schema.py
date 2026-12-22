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
    "CANDIDATE_DTYPE",
    "COMPONENT_DTYPE",
    "DETECTION_DTYPE",
    "PAIR_DTYPE",
    "POSITION_DTYPE",
    "PeakDetectionResult",
]

from dataclasses import dataclass

import numpy as np

from .footprint import Footprint

# Record type for a peak candidate: one local maximum in one plane
# (band, template) of the significance map that survived the plane's
# test for a saddle of at least a factor `kappa` below the peak.
CANDIDATE_DTYPE = np.dtype(
    [
        ("y", int),
        ("x", int),
        ("band", int),
        ("template", int),
        ("flux", float),
        ("saddle", float),
        ("position", int),
    ]
)


# Record type for a unique candidate position, the intermediate between the
# candidates and the final peaks.
POSITION_DTYPE = np.dtype(
    [
        ("y", int),
        ("x", int),
        ("template", int),
        ("flux", float),
        ("peak_sigma", float),
        ("band_flags", int),
        ("template_flags", int),
        ("plane_flags", np.int64),
        ("n_candidates", int),
        ("n_linked", int),
        ("peak", int),
        ("component", int),
        ("ambiguous", bool),
        ("max_linked_fraction", float),
        ("max_linked_peak", int),
    ]
)


# Record type for a final detection, one row per source.
DETECTION_DTYPE = np.dtype(
    [
        ("y", int),
        ("x", int),
        ("template", int),
        ("flux", float),
        ("peak_sigma", float),
        ("band_flags", int),
        ("template_flags", int),
        ("n_candidates", int),
        ("n_positions", int),
        ("n_ambiguous", int),
        ("footprint", int),
        ("location_fallback", bool),
        ("search_capped", bool),
        ("nearest_distance", float),
        ("nearest_distance_fwhm", float),
        ("stat_err_y", float),
        ("stat_err_x", float),
        ("moment_yy", float),
        ("moment_xx", float),
        ("moment_xy", float),
        ("scatter_y", float),
        ("scatter_x", float),
        ("err_y", float),
        ("err_x", float),
        ("structure_peaks", int),
        ("structure_id", int),
        ("saturated", bool),
    ]
)


# Record type for a pair of positions within the largest link radius, linked
# or not.
PAIR_DTYPE = np.dtype(
    [
        ("i", int),
        ("j", int),
        ("distance", float),
        ("linked", bool),
        ("shares_plane", bool),
        ("within_min", bool),
        ("within_max", bool),
    ]
)


# Record type for a connected component of the position graph.
COMPONENT_DTYPE = np.dtype(
    [
        ("n_nodes", int),
        ("lower_bound", int),
        ("upper_bound", int),
        ("k", int),
        ("search_ran", bool),
        ("n_visited", int),
        ("cap_hit", bool),
        ("n_min_covers", int),
    ]
)


@dataclass
class PeakDetectionResult:
    """Detected peaks and the products used to detect them.

    Attributes
    ----------
    peaks :
        Structured array of detections with dtype `DETECTION_DTYPE`, one row
        per source. Row ids link back to ``positions`` via
        ``positions["peak"]``; ``footprint`` is the index into
        ``footprints`` of the footprint containing the peak. The location,
        flags and errors are described in ``_build_detections``.
    footprints :
        The detected footprints, each holding the `Peak` objects of the
        detections inside it, brightest first. Every peak lies in exactly
        one footprint and every footprint holds at least one peak (see
        ``_build_footprints``).
    positions :
        Structured array of unique candidate positions with dtype
        `POSITION_DTYPE`, the intermediate between candidates and peaks. Row
        ids link back to ``candidates`` via ``candidates["position"]``.
        ``plane_flags`` is a bitmask of the planes (band, template) the
        position was a distinct peak in. ``peak`` and ``component`` index
        ``peaks`` and ``components``; ``n_linked``, ``ambiguous`` and the
        ``max_linked_*`` fields describe the links to other peaks (see
        ``_link_fractions``).
    candidates :
        Structured array of peak candidates with dtype `CANDIDATE_DTYPE`.
        The same source is expected to appear multiple times, once per band
        and template it is significant in. ``saddle`` is the level at which
        the candidate's basin joined a brighter candidate's basin in its plane
        (NaN for the brightest candidate in a footprint).
    significance_map :
        The per-template detection map from ``_build_significance_map``, with
        shape ``(n_templates, n_bands + 1, Ny, Nx)``. Every plane is in units
        of Gaussian sigma; the final plane is the clipped chi coadd mapped to
        sigma.
    pairs :
        Structured array of position pairs with dtype `PAIR_DTYPE`. ``i`` and
        ``j`` index ``positions``.
    components :
        Structured array of the connected components of the position graph
        with dtype `COMPONENT_DTYPE` (see ``_clique_cover``).
    metadata :
        The settings the peaks were grouped with: the per-band
        ``psf_fwhm``, the ``link_radius`` of each template, the
        ``kernel_fwhm`` of each template and band, ``min_separation``,
        ``radius_rule`` and ``search_cap``, and the ``structure_thresh`` the
        structures were found with.
    """

    peaks: np.ndarray
    footprints: list[Footprint]
    positions: np.ndarray
    candidates: np.ndarray
    significance_map: np.ndarray
    pairs: np.ndarray
    components: np.ndarray
    metadata: dict
