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

__all__ = ["add_saturated_peaks", "detect_peaks", "find_structures"]

import logging
from dataclasses import replace
from typing import Sequence

import numpy as np
from astropy.table import Table
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, label

from ..bbox import Box
from .detect_pybind11 import Footprint, Peak, get_footprints  # type: ignore
from .footprint import footprints_to_image
from .graph import RADIUS_RULES, SEARCH_CAP
from .grouping import _group_peaks, _update_nearest_distance
from .schema import (
    _CANDIDATE_SCHEMA,
    _COMPONENT_SCHEMA,
    _DETECTION_SCHEMA,
    _PAIR_SCHEMA,
    _POSITION_SCHEMA,
    CANDIDATE_DTYPE,
    DETECTION_DTYPE,
    PeakDetectionResult,
)
from .significance import _build_significance_map

logger = logging.getLogger("scarlet.detect")


def _dilate_bad_mask(mask: np.ndarray, radius: float) -> np.ndarray:
    """Grow a bad-pixel mask by a circular structuring element.

    Parameters
    ----------
    mask :
        A 2D boolean mask, `True` where a pixel is bad.
    radius :
        The dilation radius in pixels.

    Returns
    -------
    dilated :
        The dilated mask. ``mask`` is returned unchanged when ``radius`` is
        not positive or no pixel is set.

    Notes
    -----
    Starlet ringing around a bad region reaches beyond the flagged pixels, so
    the peaks it seeds have to be suppressed over a slightly wider region than
    the mask itself.
    """
    if radius <= 0 or not mask.any():
        return mask
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    element = yy**2 + xx**2 <= radius**2
    return binary_dilation(mask, structure=element)


def _find_peak_candidates(
    significance_map: np.ndarray,
    min_separation: float = 0,
    min_area: int = 4,
    peak_thresh: float = 3,
    footprint_thresh: float = 2,
    kappa: float = 3,
    origin: tuple[int, int] = (0, 0),
    bad_pixel_mask: np.ndarray | None = None,
    dilation_radius: float | Sequence[float] = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Find peak candidates in each plane of a significance map.

    Parameters
    ----------
    significance_map :
        A detection map from ``_build_significance_map``, with every plane
        in sigma.
    min_separation :
        A hard floor on the separation between peaks in a plane, in pixels.
        Peaks closer than this to a brighter peak are dropped regardless of
        the contrast test; ``0`` disables it.
    min_area :
        The minimum area of a footprint in pixels.
    peak_thresh :
        The peak detection threshold, in sigma.
    footprint_thresh :
        The footprint detection threshold, in sigma.
    kappa :
        The minimum prominence of a peak, in sigma: the peak must rise at
        least ``kappa`` above the saddle connecting it to any brighter peak
        in its footprint, otherwise it is a bump on that peak's flank and is
        culled. This is what makes two candidates in the same plane distinct
        sources (see ``_build_pairs``).
    origin :
        The ``(y, x)`` location of the lower corner of the image.
    bad_pixel_mask :
        Per-band boolean mask with shape ``(n_bands, Ny, Nx)``, `True` where a
        band is bad. Peaks inside the dilated mask of their band are dropped;
        the chi coadd plane (``band == n_bands``) uses the union across bands.
        `None` disables the suppression.
    dilation_radius :
        The radius in pixels by which ``bad_pixel_mask`` is grown before it
        suppresses peaks, to catch the filter ringing just outside a bad
        region. Either one value for every template or one per template,
        since a wider template rings further.

    Returns
    -------
    candidates :
        Structured array of candidates with dtype `CANDIDATE_DTYPE`. The
        ``template`` field is the index of the plane along the first axis of
        ``significance_map`` and the ``flux`` field is the peak significance
        in sigma.
    footprint_mask :
        Boolean image with the spatial shape of ``significance_map`` that is
        `True` in every pixel of any plane's footprint that has a peak.
    """
    y0, x0 = origin
    height, width = significance_map.shape[-2:]
    n_bands = significance_map.shape[1] - 1
    footprint_mask = np.zeros((height, width), dtype=bool)
    radii = np.broadcast_to(np.asarray(dilation_radius, dtype=float), (len(significance_map),))
    # Dilated bad mask per (band, radius), filled lazily. The chi coadd plane
    # is the union of all bands.
    dilated_masks: dict[tuple[int, float], np.ndarray] = {}
    candidates = []
    for template, (template_planes, radius) in enumerate(zip(significance_map, radii)):
        for band, plane in enumerate(template_planes):
            bad = None
            if bad_pixel_mask is not None:
                if (band, radius) not in dilated_masks:
                    raw = bad_pixel_mask.any(axis=0) if band == n_bands else bad_pixel_mask[band]
                    dilated_masks[(band, radius)] = _dilate_bad_mask(raw, radius)
                bad = dilated_masks[(band, radius)]
            footprints = get_footprints(
                plane,
                min_separation,
                min_area,
                peak_thresh,
                footprint_thresh,
                True,
                y0,
                x0,
                kappa,
            )
            for footprint in footprints:
                bottom, top, left, right = footprint.bounds
                footprint_mask[bottom - y0 : top - y0 + 1, left - x0 : right - x0 + 1] |= footprint.data
                for peak in footprint.peaks:
                    # Do not add peaks that fall on bad pixels.
                    if bad is not None and bad[peak.y - y0, peak.x - x0]:
                        continue
                    # position is -1 until _collapse_positions fills it.
                    candidates.append((peak.y, peak.x, band, template, peak.flux, peak.saddle, -1))
    return np.array(candidates, dtype=CANDIDATE_DTYPE), footprint_mask


def _build_footprints(
    footprint_mask: np.ndarray,
    peaks: np.ndarray,
    origin: tuple[int, int] = (0, 0),
) -> list[Footprint]:
    """Split the footprint mask into footprints and place the peaks in them.

    Parameters
    ----------
    footprint_mask :
        The union of the per-plane footprints from ``_find_peak_candidates``.
    peaks :
        The detections with dtype `DETECTION_DTYPE`. The ``footprint`` field
        is filled in place.
    origin :
        The ``(y, x)`` location of the lower corner of ``footprint_mask``.

    Returns
    -------
    footprints :
        The connected components of ``footprint_mask`` that contain at least
        one peak, each holding a `Peak` per detection inside it, brightest
        first. The `Peak` flux is the detection's ``peak_sigma``.

    Raises
    ------
    RuntimeError
        Raised if a peak lies outside every footprint. Every peak is located
        at a candidate inside one of the per-plane footprints, so this
        indicates a bug upstream.

    Notes
    -----
    Per-plane footprints of the same source differ in extent (and may be
    split or merged) from one plane to the next, so a footprint is identified
    with a source only after the peaks are grouped: the mask is relabeled into
    4-connected components and each peak is looked up in the component that
    contains it. A component whose candidates were all grouped with a peak
    located in another component ends up with no peak and is dropped, so
    ``footprints`` never holds an empty footprint.
    """
    y0, x0 = origin
    if len(peaks) == 0:
        return []
    components = get_footprints(
        footprint_mask.astype(np.float32),
        min_separation=0,
        min_area=1,
        peak_thresh=0,
        footprint_thresh=0.5,
        find_peaks=False,
        y0=y0,
        x0=x0,
    )
    bbox = Box(footprint_mask.shape, origin=origin)
    # Labels are the component index plus one, zero outside every footprint.
    labels = footprints_to_image(components, bbox).data
    component_of = labels[peaks["y"] - y0, peaks["x"] - x0] - 1
    if np.any(component_of < 0):
        raise RuntimeError("A detected peak lies outside every footprint")

    # Most significant first within a footprint, matching get_footprints.
    order = np.lexsort((-peaks["peak_sigma"], component_of))
    footprints: list[Footprint] = []
    footprint_of = np.empty(len(peaks), dtype=int)
    last = -1
    for row in order:
        component = component_of[row]
        if component != last:
            footprints.append(components[component])
            last = component
        footprint_of[row] = len(footprints) - 1
        footprints[-1].add_peak(
            Peak(int(peaks["y"][row]), int(peaks["x"][row]), float(peaks["peak_sigma"][row]))
        )
    peaks["footprint"] = footprint_of
    return footprints


def find_structures(
    peaks: Table | np.ndarray,
    significance: np.ndarray,
    origin: tuple[int, int] = (0, 0),
    structure_thresh: float = 1.0,
) -> None:
    """Label each peak with the structure that contains it.

    A structure is a connected region of pixels at or above
    ``structure_thresh`` in the chi coadd of the narrowest template
    searched. Pixels are connected through their edges and not their corners,
    which is the default of `scipy.ndimage.label`.

    Parameters
    ----------
    peaks :
        The detections, all inside ``significance``, as a table or a
        structured array with dtype `DETECTION_DTYPE`. The
        ``structure_peaks`` and ``structure_id`` fields are filled in place.
    significance :
        The chi coadd plane of the narrowest template searched, with shape
        ``(Ny, Nx)`` and in units of Gaussian sigma.
    origin :
        The ``(y, x)`` location of the lower corner of ``significance``.
    structure_thresh :
        The threshold in sigma at or above which pixels of ``significance``
        are connected into structures.

    Notes
    -----
    Spiral arms and star forming regions of a resolved galaxy are detected
    as separate peaks, which the deblender wants but a catalog user may not.
    In the chi coadd of a narrow template the pieces of a galaxy are
    connected at a low threshold into one structure. The peaks of a
    structure share a ``structure_id`` (counting from one, in raster order
    of the structure's first pixel), and ``structure_peaks`` is the number
    of peaks it holds. A structure of three or more peaks is nearly always a
    shredded galaxy, whereas a structure of two is usually a pair of blended
    stars, so ``structure_peaks`` is left for the user to cut on.

    A peak found only in one band, or only in a wider template, can sit on a
    pixel below ``structure_thresh`` and belongs to no structure: its
    ``structure_peaks`` and ``structure_id`` are both zero.
    """
    y0, x0 = origin
    peaks["structure_peaks"] = 0
    peaks["structure_id"] = 0
    if len(peaks) == 0:
        return
    labels, n_labels = label(significance >= structure_thresh)
    label_of = labels[peaks["y"] - y0, peaks["x"] - x0]
    used = np.unique(label_of[label_of > 0])
    # Dense ids for the labels that hold a peak, zero for the rest.
    structure_of = np.zeros(n_labels + 1, dtype=int)
    structure_of[used] = np.arange(1, len(used) + 1)
    structure_id = structure_of[label_of]
    counts = np.bincount(structure_id, minlength=len(used) + 1)
    counts[0] = 0
    peaks["structure_id"] = structure_id
    peaks["structure_peaks"] = counts[structure_id]


def detect_peaks(
    *,
    detection_image: np.ndarray,
    sigma: np.ndarray,
    origin: tuple[int, int] | None = None,
    min_separation: float | None = None,
    min_area: int = 4,
    peak_thresh: float = 3,
    footprint_thresh: float = 2,
    psf_fwhm: float | Sequence[float] = 3.5,
    kappa: float = 3.0,
    bad_pixel_mask: np.ndarray | None = None,
    dilation_radius: float | Sequence[float] = 0,
    link_radius: Sequence[float] | None = None,
    kernel_fwhm: np.ndarray | None = None,
    radius_rule: str = "min",
    search_cap: int = SEARCH_CAP,
    count_covers: bool = False,
    structure_thresh: float = 1.0,
) -> PeakDetectionResult:
    """Detect peaks across the bands and templates of a filtered image.

    Parameters
    ----------
    detection_image :
        The image filtered with each detection template, with shape
        ``(n_templates, n_bands, Ny, Nx)`` and the narrowest template first.
        This is a slice of the starlets from `build_detection_starlets`, the
        output of `build_compensated_gaussians`, or the image filtered with
        any other zero-sum templates. The templates are identified in the
        outputs by their index along the first axis.
    sigma :
        The noise std of ``detection_image``, shaped to broadcast against it.
    origin :
        The ``(y, x)`` location of the lower corner of the image.
    min_separation :
        A hard floor on the separation between peaks within a plane, in
        pixels; ``0`` disables it and relies on ``kappa`` alone.
        `None` uses the smallest PSF FWHM to calculate the minimum separation
        based on two Gaussians of equal amplitude.
    min_area :
        The minimum area of a footprint in pixels.
    peak_thresh :
        The peak detection threshold, in sigma.
    footprint_thresh :
        The footprint detection threshold, in sigma.
    psf_fwhm :
        The PSF FWHM in pixels, either one value for every band or one per
        band. The per-band values break ties in the peak location and scale
        the distance to the nearest neighbor.
    kappa :
        The minimum prominence in sigma of a peak above its saddle to a
        brighter peak in the same plane; smaller bumps are culled.
    bad_pixel_mask :
        Per-band boolean mask with shape ``(n_bands, Ny, Nx)``, `True` for
        pixels that are bad in that band. Candidate peaks that fall within
        ``dilation_radius`` of a bad pixel in a given band are suppressed
        in that band only. This allows eg. saturated sources in one band to
        be detected in other, clean, bands.
        `None` disables the suppression.
    dilation_radius :
        The radius in pixels by which ``bad_pixel_mask`` is grown before it
        suppresses peaks, to catch the filter ringing just outside a bad
        region. Either one value for every template or one per template.
    link_radius :
        The radius in pixels within which a position in each template links
        to positions in other planes, one value per template. `None` uses the
        largest ``psf_fwhm`` for every template. See `starlet_link_radius`
        for starlets.
    kernel_fwhm :
        The FWHM in pixels of a point source in each plane, with shape
        ``(n_templates, n_bands)``, which sets the position errors. `None`
        uses ``psf_fwhm`` for every template. See `starlet_kernel_fwhm` for
        starlets.
    radius_rule :
        Whether two positions link within the smaller (``"min"``) or larger
        (``"max"``) of their link radii; see ``_build_pairs``.
    search_cap :
        The number of nodes the exact clique cover search may visit in a
        component before it falls back to the greedy cover; see
        ``_clique_cover``.
    count_covers :
        Count the distinct minimum covers of small components; see
        ``_clique_cover``. This is a diagnostic that should always be
        ``False`` in production.
    structure_thresh :
        The threshold in sigma that connects the chi coadd of the first
        template into structures; see ``find_structures``.

    Returns
    -------
    result :
        The detected peaks, their footprints, and the intermediate detection
        products.

    Raises
    ------
    ValueError
        Raised if ``detection_image`` is not 4D, if ``bad_pixel_mask`` is
        given and does not match the bands and pixels of ``detection_image``,
        if ``psf_fwhm`` is a sequence without one value per band, if
        ``link_radius`` or a sequence ``dilation_radius`` does not have one
        value per template, if ``kernel_fwhm`` does not have one value per
        template and band, or if ``radius_rule`` is not a key of
        `RADIUS_RULES`.
    """
    if detection_image.ndim != 4:
        raise ValueError("detection_image must be 4D (templates, bands, Ny, Nx)")
    n_templates, n_bands = detection_image.shape[:2]
    band_fwhm = np.asarray(psf_fwhm, dtype=float)
    if band_fwhm.ndim == 0:
        band_fwhm = np.full(n_bands, float(band_fwhm))
    elif band_fwhm.shape != (n_bands,):
        raise ValueError(f"psf_fwhm must be a scalar or have one value per band, got {band_fwhm.shape}")
    if radius_rule not in RADIUS_RULES:
        raise ValueError(f"radius_rule must be one of {list(RADIUS_RULES)}, got {radius_rule!r}")
    if link_radius is None:
        template_radius = np.full(n_templates, band_fwhm.max())
    else:
        template_radius = np.asarray(link_radius, dtype=float)
        if template_radius.shape != (n_templates,):
            raise ValueError(f"link_radius must have one value per template, got {template_radius.shape}")
    if kernel_fwhm is None:
        plane_fwhm = np.tile(band_fwhm, (n_templates, 1))
    else:
        plane_fwhm = np.asarray(kernel_fwhm, dtype=float)
        if plane_fwhm.shape != (n_templates, n_bands):
            raise ValueError(f"kernel_fwhm must have shape (n_templates, n_bands), got {plane_fwhm.shape}")
    if np.ndim(dilation_radius) != 0 and np.shape(dilation_radius) != (n_templates,):
        raise ValueError(
            "dilation_radius must be a scalar or have one value per template, "
            f"got {np.shape(dilation_radius)}"
        )
    if min_separation is None:
        min_separation = band_fwhm.min() * 0.84932
    if origin is None:
        origin = (0, 0)
    if bad_pixel_mask is not None and bad_pixel_mask.shape != detection_image.shape[1:]:
        raise ValueError("bad_pixel_mask must have the shape (n_bands, Ny, Nx) of detection_image")
    significance_map = _build_significance_map(detection_image, sigma)
    candidates, footprint_mask = _find_peak_candidates(
        significance_map,
        min_separation,
        min_area,
        peak_thresh,
        footprint_thresh,
        kappa,
        origin,
        bad_pixel_mask,
        dilation_radius,
    )
    positions, peaks, pairs, components = _group_peaks(
        candidates,
        n_bands,
        band_fwhm,
        template_radius,
        plane_fwhm,
        radius_rule,
        search_cap,
        count_covers,
    )
    footprints = _build_footprints(footprint_mask, peaks, origin)
    # Only the narrowest template separates the pieces of a galaxy from the
    # sky while keeping them connected; wider templates merge neighbors.
    find_structures(peaks, significance_map[0, -1], origin, structure_thresh)
    metadata = {
        "psf_fwhm": band_fwhm.tolist(),
        "link_radius": template_radius.tolist(),
        "kernel_fwhm": plane_fwhm.tolist(),
        "min_separation": float(min_separation),
        "radius_rule": radius_rule,
        "search_cap": int(search_cap),
        "structure_thresh": float(structure_thresh),
    }
    return PeakDetectionResult(
        peaks=_DETECTION_SCHEMA.to_table(peaks, metadata),
        footprints=footprints,
        positions=_POSITION_SCHEMA.to_table(positions, metadata),
        candidates=_CANDIDATE_SCHEMA.to_table(candidates, metadata),
        significance_map=significance_map,
        pairs=_PAIR_SCHEMA.to_table(pairs, metadata),
        components=_COMPONENT_SCHEMA.to_table(components, metadata),
        metadata=metadata,
    )


def _deepest_pixel(region: np.ndarray) -> tuple[int, int]:
    """Find the pixel of a region that is farthest from its edge.

    Parameters
    ----------
    region :
        A 2D boolean image with at least one `True` pixel. The border of the
        image counts as an edge.

    Returns
    -------
    y, x :
        The index of the pixel. A tie goes to the pixel closest to the
        centroid.

    Notes
    -----
    The widest part of a saturated region is the core of the star. A bleed
    trail shifts the centroid along the trail but leaves this pixel in place.
    """
    depth = distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
    deepest = np.argwhere(depth == depth.max())
    centroid = np.argwhere(region).mean(axis=0)
    y, x = deepest[np.argmin(np.sum((deepest - centroid) ** 2, axis=1))]
    return int(y), int(x)


def add_saturated_peaks(
    result: PeakDetectionResult,
    saturated: np.ndarray,
    bad_pixel_mask: np.ndarray,
    dilation_radius: float | Sequence[float] = 0,
    origin: tuple[int, int] = (0, 0),
) -> PeakDetectionResult:
    """Add a peak to every saturated region that is suppressed in all bands.

    Parameters
    ----------
    result :
        The detections from `detect_peaks`. It is not modified.
    saturated :
        Per-band boolean mask with shape ``(n_bands, Ny, Nx)``, `True` where
        a band is saturated.
    bad_pixel_mask :
        The mask of the same shape that was passed to `detect_peaks`.
    dilation_radius :
        The value that was passed to `detect_peaks`.
    origin :
        The ``(y, x)`` location of the lower corner of the masks.

    Returns
    -------
    result :
        The detections, followed by the added peaks. An added peak is flagged
        ``saturated`` and has NaN for its significance and position errors.
        Its location is only approximate. The neighbor, structure and
        footprint fields of every peak account for the added ones.

    Raises
    ------
    ValueError
        Raised if the shape of a mask does not match the detections.

    Notes
    -----
    Suppressing the peaks near bad pixels also removes a saturated star that
    has no clean band, and leaves the deblender without a source for its flux.

    A region is made of the pixels where every band suppresses its peaks and
    at least one band is saturated. Think of it like a saturated footprint.
    It cannot contain a detection, so each
    region is given one peak, at its widest point. A saturated star is bright
    enough to be detected in any band that is clean, so a saturated region
    with a clean band and no detection, such as a piece of a bleed trail, is
    not given a peak.
    """
    shape = (result.significance_map.shape[1] - 1,) + result.significance_map.shape[-2:]
    for name, mask in (("saturated", saturated), ("bad_pixel_mask", bad_pixel_mask)):
        if mask.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {mask.shape}")

    # A peak that survives in any template is a detection, so the template
    # with the smallest radius decides where nothing survives.
    radius = float(np.min(dilation_radius))
    # Create the union of the saturated mask in each band.
    # This ensures that only saturated regions have peaks added.
    added_mask = saturated.any(axis=0)
    for band_mask in bad_pixel_mask:
        # If a band is bad for some other reason then it can't
        # be used for detection. So any pixel that is saturated in
        # one band and has bad pixels of any kind in all of the
        # others should have a peak added to the catalog.
        added_mask &= _dilate_bad_mask(band_mask, radius)
    if not added_mask.any():
        # No saturated pixels lacked signal in all bands,
        # so there is nothing to add.
        return result

    # Find the deepest pixel of each connected region of the added mask.
    y0, x0 = origin
    labels, _ = label(added_mask, structure=np.ones((3, 3)))
    added_yx = []
    for region_id, slices in enumerate(find_objects(labels), start=1):
        y, x = _deepest_pixel(labels[slices] == region_id)
        added_yx.append((y + slices[0].start + y0, x + slices[1].start + x0))

    # Fill the fields of the added peaks.
    added = np.zeros(len(added_yx), dtype=DETECTION_DTYPE)
    for column in _DETECTION_SCHEMA.columns:
        if column.dtype is float:
            added[column.name] = np.nan
    added["y"], added["x"] = np.transpose(added_yx)
    added["template"] = -1
    added["saturated"] = True
    # Update the peaks with the added ones and recalculate the nearest
    # neighbor distances.
    peaks = np.concatenate([result.peaks.as_array(), added])
    _update_nearest_distance(peaks, np.asarray(result.metadata["psf_fwhm"], dtype=float))

    # Rebuild the footprints with the added peaks.
    footprint_mask = footprints_to_image(result.footprints, Box(shape[1:], origin=origin)).data > 0
    footprints = _build_footprints(footprint_mask | added_mask, peaks, origin)
    find_structures(peaks, result.significance_map[0, -1], origin, result.metadata["structure_thresh"])
    logger.info("Added %d peaks in saturated regions", len(added))
    return replace(result, peaks=_DETECTION_SCHEMA.to_table(peaks, result.peaks.meta), footprints=footprints)
