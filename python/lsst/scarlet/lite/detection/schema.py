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
from astropy.table import Table

from .footprint import Footprint


@dataclass(frozen=True)
class _Column:
    """A column of a detection table.

    Attributes
    ----------
    name :
        The name of the column.
    dtype :
        The type of the column.
    description :
        What the column holds.
    unit :
        The unit of the column, in a form `astropy.units` can parse.
    """

    name: str
    dtype: type
    description: str
    unit: str | None = None


class _TableSchema:
    """The columns of a detection table.

    Parameters
    ----------
    columns :
        The columns, in order.

    Notes
    -----
    The detection code fills its records as numpy structured arrays of
    ``dtype``. Grouping assigns rows, indexes with integer arrays and
    concatenates inside loops, all of which are slower on an
    `astropy.table.Table`, so the records only become tables in the result
    handed back to the caller (see `PeakDetectionResult`).
    """

    def __init__(self, columns: list[_Column]):
        self.columns = tuple(columns)
        self.dtype = np.dtype([(column.name, column.dtype) for column in columns])

    def to_table(self, array: np.ndarray, meta: dict | None = None) -> Table:
        """Convert a structured array into a table with described columns.

        Parameters
        ----------
        array :
            Structured array with dtype ``dtype``.
        meta :
            The metadata of the table.

        Returns
        -------
        table :
            A copy of ``array`` with the description and unit of each column
            set.
        """
        table = Table(array, meta=meta)
        for column in self.columns:
            table[column.name].description = column.description
            table[column.name].unit = column.unit
        return table


# A peak candidate: one local maximum in one plane (band, template) of the
# significance map that survived the plane's test for a saddle of at least a
# factor `kappa` below the peak.
_CANDIDATE_SCHEMA = _TableSchema(
    [
        _Column("y", int, "Row of the candidate", "pix"),
        _Column("x", int, "Column of the candidate", "pix"),
        _Column("band", int, "Index of the band the candidate is in. The last element is the chi coadd"),
        _Column("template", int, "Index of the template the candidate is in"),
        _Column("flux", float, "Significance of the candidate, in Gaussian sigma"),
        _Column(
            "saddle",
            float,
            "Significance in sigma at which the basin of the candidate joined that of a brighter "
            "candidate in its plane; NaN for the brightest candidate in a footprint",
        ),
        _Column("position", int, "Row of the candidate's position in the positions table"),
    ]
)
CANDIDATE_DTYPE = _CANDIDATE_SCHEMA.dtype

# A unique candidate position, the intermediate between the candidates and
# the final peaks.
_POSITION_SCHEMA = _TableSchema(
    [
        _Column("y", int, "Row of the position", "pix"),
        _Column("x", int, "Column of the position", "pix"),
        _Column("template", int, "Lowest template index of the candidates at the position"),
        _Column("flux", float, "Significance in sigma of the brightest candidate in ``template``"),
        _Column("peak_sigma", float, "Largest significance in sigma of the candidates at the position"),
        _Column(
            "band_flags",
            int,
            "Bitmask of the bands with a candidate at the position; bit n_bands is the chi coadd",
        ),
        _Column("template_flags", int, "Bitmask of the templates with a candidate at the position"),
        _Column(
            "plane_flags",
            np.int64,
            "Bitmask of the planes (band, template) with a candidate at the position",
        ),
        _Column("n_candidates", int, "Number of candidates at the position"),
        _Column(
            "n_linked",
            int,
            "Number of peaks with every position linked to this one, counting its own",
        ),
        _Column("peak", int, "Row of the position's peak in the peaks table"),
        _Column("component", int, "Row of the position's component in the components table"),
        _Column("ambiguous", bool, "True if n_linked > 1, so the position could belong to another peak"),
        _Column(
            "max_linked_fraction",
            float,
            "Largest fraction of the positions of another peak that are linked to this one; 0 if none",
        ),
        _Column("max_linked_peak", int, "Peak that max_linked_fraction refers to; -1 if none"),
    ]
)
POSITION_DTYPE = _POSITION_SCHEMA.dtype

# A final detection, one row per source.
_DETECTION_SCHEMA = _TableSchema(
    [
        _Column("y", int, "Row of the peak", "pix"),
        _Column("x", int, "Column of the peak", "pix"),
        _Column(
            "template",
            int,
            "Lowest template index of the positions that represent the peak; -1 for a saturated peak",
        ),
        _Column("flux", float, "Significance in sigma of the position that locates the peak"),
        _Column(
            "peak_sigma",
            float,
            "Largest significance in sigma of the positions that represent the peak",
        ),
        _Column(
            "band_flags",
            int,
            "Bitmask of the bands the peak was detected in; bit n_bands is the chi coadd",
        ),
        _Column("template_flags", int, "Bitmask of the templates the peak was detected in"),
        _Column("n_candidates", int, "Number of candidates merged into the peak"),
        _Column("n_positions", int, "Number of positions merged into the peak"),
        _Column(
            "n_ambiguous",
            int,
            "Number of positions in the peak that could belong to another peak",
        ),
        _Column("footprint", int, "Index of the footprint that contains the peak"),
        _Column(
            "location_fallback",
            bool,
            "True if every position in the peak is ambiguous, so all of them represent it",
        ),
        _Column(
            "search_capped",
            bool,
            "True if the clique search of the peak's component hit its cap, "
            "so the component may hold more peaks than necessary",
        ),
        _Column("nearest_distance", float, "Distance to the nearest other peak", "pix"),
        _Column(
            "nearest_distance_fwhm",
            float,
            "nearest_distance in units of the smallest PSF FWHM of the bands the peak was detected in",
        ),
        _Column("stat_err_y", float, "Statistical error on y from the peak significance", "pix"),
        _Column("stat_err_x", float, "Statistical error on x from the peak significance", "pix"),
        _Column("moment_yy", float, "Second moment in y of the candidates about the peak", "pix2"),
        _Column("moment_xx", float, "Second moment in x of the candidates about the peak", "pix2"),
        _Column("moment_xy", float, "Cross moment of the candidates about the peak", "pix2"),
        _Column(
            "scatter_y",
            float,
            "Robust scatter in y of the candidates; NaN with fewer than 3 candidates",
            "pix",
        ),
        _Column(
            "scatter_x",
            float,
            "Robust scatter in x of the candidates; NaN with fewer than 3 candidates",
            "pix",
        ),
        _Column(
            "err_y",
            float,
            "Provisional error on y: the largest of stat_err_y, scatter_y and 1/sqrt(12)",
            "pix",
        ),
        _Column(
            "err_x",
            float,
            "Provisional error on x: the largest of stat_err_x, scatter_x and 1/sqrt(12)",
            "pix",
        ),
        _Column("structure_peaks", int, "Number of peaks in the structure of the peak; 0 if it has none"),
        _Column(
            "structure_id",
            int,
            "Id of the structure that contains the peak, counting from 1; 0 if none",
        ),
        _Column("saturated", bool, "True if the peak was added to a saturated region"),
    ]
)
DETECTION_DTYPE = _DETECTION_SCHEMA.dtype

# A pair of positions within the largest link radius, linked or not.
_PAIR_SCHEMA = _TableSchema(
    [
        _Column("i", int, "Row of the first position in the positions table"),
        _Column("j", int, "Row of the second position in the positions table; j > i"),
        _Column("distance", float, "Distance between the positions", "pix"),
        _Column(
            "linked",
            bool,
            "True if the pair is within the link radius and shares no plane, "
            "so the positions may be one source",
        ),
        _Column("shares_plane", bool, "True if both positions have a candidate in the same plane"),
        _Column("within_min", bool, "True if distance is within the smaller link radius of the pair"),
        _Column("within_max", bool, "True if distance is within the larger link radius of the pair"),
    ]
)
PAIR_DTYPE = _PAIR_SCHEMA.dtype

# A connected component of the position graph.
_COMPONENT_SCHEMA = _TableSchema(
    [
        _Column("n_nodes", int, "Number of positions in the component"),
        _Column("lower_bound", int, "Lower bound on the number of peaks in the component"),
        _Column("upper_bound", int, "Number of peaks in the greedy cover of the component"),
        _Column("k", int, "Number of peaks the component was split into"),
        _Column("search_ran", bool, "True if the bounds differed, so the exact search ran"),
        _Column("n_visited", int, "Number of nodes the exact search visited"),
        _Column("cap_hit", bool, "True if the exact search hit its cap, so the greedy cover was kept"),
        _Column(
            "n_min_covers",
            int,
            "Number of distinct minimum covers of the component; -1 if they were not counted",
        ),
    ]
)
COMPONENT_DTYPE = _COMPONENT_SCHEMA.dtype


@dataclass
class PeakDetectionResult:
    """Detected peaks and the products used to detect them.

    Attributes
    ----------
    peaks :
        The detections, one row per source. Row ids link back to
        ``positions`` via ``positions["peak"]``; ``footprint`` is the index
        into ``footprints`` of the footprint containing the peak.
    footprints :
        The detected footprints, each holding the `Peak` objects of the
        detections inside it, brightest first. Every peak lies in exactly
        one footprint and every footprint holds at least one peak.
    positions :
        The unique candidate positions, the intermediate between candidates
        and peaks. Row ids link back to ``candidates`` via
        ``candidates["position"]``.
    candidates :
        The peak candidates. The same source is expected to appear multiple
        times, once per band and template it is significant in.
    significance_map :
        The per-template detection map, with shape
        ``(n_templates, n_bands + 1, Ny, Nx)``. Every plane is in units of
        Gaussian sigma; the final plane is the clipped chi coadd mapped to
        sigma.
    pairs :
        The pairs of positions within the largest link radius. ``i`` and
        ``j`` index ``positions``.
    components :
        The connected components of the position graph.
    metadata :
        The settings the peaks were grouped with: the per-band
        ``psf_fwhm``, the ``link_radius`` of each template, the
        ``kernel_fwhm`` of each template and band, ``min_separation``,
        ``radius_rule`` and ``search_cap``, and the ``structure_thresh`` the
        structures were found with. Each table holds a copy in its ``meta``.

    Notes
    -----
    Every column of a table has a ``description``, and a ``unit`` where it
    has one. The columns of ``peaks``, ``positions``, ``candidates``,
    ``pairs`` and ``components`` are those of `DETECTION_DTYPE`,
    `POSITION_DTYPE`, `CANDIDATE_DTYPE`, `PAIR_DTYPE` and `COMPONENT_DTYPE`.

    The tables are built once, when `detect_peaks` returns. The functions
    that fill them work on numpy structured arrays of those dtypes, which
    are faster than a table for the row assignment and integer indexing
    that grouping does. Use `astropy.table.Table.as_array` to recover the
    structured array of a table.
    """

    peaks: Table
    footprints: list[Footprint]
    positions: Table
    candidates: Table
    significance_map: np.ndarray
    pairs: Table
    components: Table
    metadata: dict
