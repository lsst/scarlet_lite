from .detect_pybind11 import (  # type: ignore
    Peak,
    get_connected_multipeak,
    get_connected_pixels,
    get_footprints,
    get_peaks,
    peaks_to_footprints,
)
from .filters import *
from .footprint import *
from .significance import *

# Peak detection returns astropy tables. astropy is an optional dependency,
# installed with the ``detect`` extra.
try:
    import astropy.table
except ImportError:
    pass
else:
    from . import graph, grouping
    from .detect import *
    from .schema import *
