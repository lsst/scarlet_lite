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

"""Deprecated location of the compiled detection module.

.. deprecated:: v31.0
    Use `lsst.scarlet.lite.detection.detect_pybind11` instead. This module
    will be removed after v31.0.
"""

from deprecated.sphinx import deprecated  # type: ignore

from .detection import detect_pybind11 as _detect_pybind11  # type: ignore

# The classes are not wrapped: `deprecated` patches ``__new__`` on the class
# it decorates, which would make every construction warn, including those
# through `lsst.scarlet.lite.detection`.
Footprint = _detect_pybind11.Footprint
Peak = _detect_pybind11.Peak


@deprecated(
    reason="Moved to lsst.scarlet.lite.detection.detect_pybind11.get_connected_pixels. "
    "lsst.scarlet.lite.detect_pybind11 will be removed after v31.0.",
    version="v31.0",
    category=FutureWarning,
)
def get_connected_pixels(*args, **kwargs):
    """See `lsst.scarlet.lite.detection.detect_pybind11`."""
    return _detect_pybind11.get_connected_pixels(*args, **kwargs)


@deprecated(
    reason="Moved to lsst.scarlet.lite.detection.detect_pybind11.get_connected_multipeak. "
    "lsst.scarlet.lite.detect_pybind11 will be removed after v31.0.",
    version="v31.0",
    category=FutureWarning,
)
def get_connected_multipeak(*args, **kwargs):
    """See `lsst.scarlet.lite.detection.detect_pybind11`."""
    return _detect_pybind11.get_connected_multipeak(*args, **kwargs)


@deprecated(
    reason="get_peaks is no longer used by get_footprints and will be removed after v31.0. "
    "Use lsst.scarlet.lite.detection.get_footprints, which returns each footprint with its peaks.",
    version="v31.0",
    category=FutureWarning,
)
def get_peaks(*args, **kwargs):
    """See `lsst.scarlet.lite.detection.detect_pybind11`."""
    return _detect_pybind11.get_peaks(*args, **kwargs)


@deprecated(
    reason="Moved to lsst.scarlet.lite.detection.detect_pybind11.get_footprints. "
    "lsst.scarlet.lite.detect_pybind11 will be removed after v31.0.",
    version="v31.0",
    category=FutureWarning,
)
def get_footprints(*args, **kwargs):
    """See `lsst.scarlet.lite.detection.detect_pybind11`."""
    return _detect_pybind11.get_footprints(*args, **kwargs)
