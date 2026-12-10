from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from deprecated.sphinx import deprecated  # type: ignore
from numpy.typing import DTypeLike

from ..bbox import Box
from ..blend import Blend
from ..observation import Observation
from ..psf import ImagePsf, Psf
from .blend_base import ScarletBlendBaseData
from .migration import PRE_SCHEMA, MigrationRegistry, migration
from .psf import PsfBaseData
from .source import ScarletSourceBaseData
from .utils import decode_metadata, encode_metadata, extract_from_metadata

__all__ = ["ScarletBlendData"]

CURRENT_SCHEMA = "1.1.0"
BLEND_TYPE = "blend"
MigrationRegistry.set_current(BLEND_TYPE, CURRENT_SCHEMA)
logger = logging.getLogger(__name__)


def _resolve_psf(value: Psf | PsfBaseData | np.ndarray, bands: tuple) -> Psf:
    """Convert a PSF in any supported form into a `Psf`.

    Parameters
    ----------
    value :
        A `Psf`, a PSF data object, or a legacy ``(bands, y, x)`` array.
    bands :
        The bands of the PSF, used only for a legacy array.

    Returns
    -------
    result :
        ``value`` as a `Psf`.
    """
    if isinstance(value, Psf):
        return value
    if isinstance(value, PsfBaseData):
        return value.to_psf()
    return ImagePsf(value, bands=bands)


@dataclass(kw_only=True)
class ScarletBlendData(ScarletBlendBaseData):
    """Data for an entire blend.

    Attributes
    ----------
    blend_type :
        The type of blend being stored.
    metadata :
        Metadata associated with the blend,
        for example the order of bands.
    origin :
        The lower bound of the blend's bounding box.
    shape :
        The shape of the blend's bounding box.
    sources :
        Data for the sources contained in the blend,
        indexed by the source id.
    psf :
        The observed PSF, or `None` if it is not stored with the blend
        (see ``persist_psf`` in `Blend.to_data`).
    model_psf :
        The model PSF, or `None` if it is not stored with the blend.
    version :
        The schema version of the stored data.
    """

    blend_type: str = BLEND_TYPE
    origin: tuple[int, int]
    shape: tuple[int, int]
    sources: dict[Any, ScarletSourceBaseData]
    psf: PsfBaseData | None = None
    model_psf: PsfBaseData | None = None
    version: str = CURRENT_SCHEMA

    @cached_property
    def bbox(self) -> Box:
        """The bounding box of the blend"""
        return Box(self.shape, origin=self.origin)

    def as_dict(self) -> dict:
        """Return the object encoded into a dict for JSON serialization

        Returns
        -------
        result :
            The object encoded as a JSON compatible dict
        """
        result: dict[str, Any] = {
            "blend_type": self.blend_type,
            "origin": self.origin,
            "shape": self.shape,
            "sources": {bid: source.as_dict() for bid, source in self.sources.items()},
            "version": self.version,
        }
        if self.psf is not None:
            result["psf"] = self.psf.as_dict()
        if self.model_psf is not None:
            result["model_psf"] = self.model_psf.as_dict()
        if self.metadata is not None:
            result["metadata"] = encode_metadata(self.metadata)
        return result

    @classmethod
    def from_dict(cls, data: dict, dtype: DTypeLike = np.float32) -> ScarletBlendData:
        """Reconstruct `ScarletBlendData` from JSON compatible
        dict.

        Parameters
        ----------
        data :
            Dictionary representation of the object
        dtype :
            Datatype of the resulting model.

        Returns
        -------
        result :
            The reconstructed object
        """
        data = MigrationRegistry.migrate(BLEND_TYPE, data)
        metadata = data.get("metadata", None)
        psf = data.get("psf", None)
        model_psf = data.get("model_psf", None)

        return cls(
            origin=tuple(data["origin"]),  # type: ignore
            shape=tuple(data["shape"]),  # type: ignore
            sources={
                bid: ScarletSourceBaseData.from_dict(source, dtype=dtype)
                for bid, source in data["sources"].items()
            },
            psf=PsfBaseData.from_dict(psf, dtype=dtype) if psf is not None else None,
            model_psf=PsfBaseData.from_dict(model_psf, dtype=dtype) if model_psf is not None else None,
            metadata=decode_metadata(metadata),
        )

    def minimal_data_to_blend(
        self,
        model_psf: np.ndarray | Psf | PsfBaseData | None = None,
        psf: np.ndarray | Psf | PsfBaseData | None = None,
        bands: tuple[str] | None = None,
        dtype: DTypeLike = np.float32,
    ) -> Blend:
        """Convert the storage data model into a scarlet lite blend

        Parameters
        ----------
        model_psf :
            PSF in model space (usually a nyquist sampled circular Gaussian).
            If not provided, the model PSF stored in the blend data is used.
            Passing an array is deprecated.
        psf :
            The PSF of the observation.
            If not provided, the PSF stored in the blend data is used.
            Passing an array is deprecated.
        bands :
            The bands in the blend model.
            If not provided, the bands stored in the blend data are used,
            or else the bands of the observed PSF.
        dtype :
            The data type of the model that is generated.

        Returns
        -------
        blend :
            A scarlet blend model extracted from persisted data.
        """
        # An array read from the metadata of a legacy blend is supported
        # without a warning.
        if isinstance(model_psf, np.ndarray):
            warnings.warn(
                "Passing an ndarray as `model_psf` to `minimal_data_to_blend` is "
                "deprecated and will be unsupported after v31.0. Wrap it in an "
                "`ImagePsf` instead.",
                FutureWarning,
                stacklevel=2,
            )
        if isinstance(psf, np.ndarray):
            warnings.warn(
                "Passing an ndarray as `psf` to `minimal_data_to_blend` is "
                "deprecated and will be unsupported after v31.0. Wrap it in an "
                "`ImagePsf` instead.",
                FutureWarning,
                stacklevel=2,
            )

        # Use the argument, then the blend attribute, then legacy metadata.
        if psf is None:
            psf = self.psf
        if model_psf is None:
            model_psf = self.model_psf
        if psf is None:
            psf = extract_from_metadata(psf, self.metadata, "psf")
        if model_psf is None:
            model_psf = extract_from_metadata(model_psf, self.metadata, "model_psf")
        _bands: Any = bands
        if _bands is None and self.metadata is not None:
            _bands = self.metadata.get("bands")

        if psf is None:
            raise ValueError("No psf was passed and none is stored in the blend data or its metadata")
        if model_psf is None:
            raise ValueError("No psf was passed and none is stored in the blend data or its metadata")

        psf = _resolve_psf(psf, bands=tuple(_bands) if _bands is not None else ())
        model_psf = _resolve_psf(model_psf, bands=())
        if _bands is None:
            _bands = psf.bands

        model_box = self.bbox
        observation = Observation.empty(
            bands=_bands,
            psf=psf,
            model_psf=model_psf,
            bbox=model_box,
            dtype=dtype,
        )
        return self.to_blend(observation)

    def to_blend(self, observation: Observation) -> Blend:
        """Convert the storage data model into a scarlet lite blend

        Parameters
        ----------
        observation :
            The observation that contains the blend.
            If `observation` is ``None`` then an `Observation` containing
            no image data is initialized.

        Returns
        -------
        blend :
            A scarlet blend model extracted from persisted data.
        """
        sources = []
        for sid, source_data in self.sources.items():
            source = source_data.to_source(observation)
            # Ensure that the source id is persisted to its metadata
            if source.metadata is None:
                source.metadata = {}
            if "id" not in source.metadata:
                source.metadata["id"] = sid
            sources.append(source)

        return Blend(sources=sources, observation=observation, metadata=self.metadata)

    @staticmethod
    @deprecated(
        reason="ScarletBlendData.from_blend is deprecated. Use blend.to_data() instead.",
        version="v30.0",
        category=FutureWarning,
    )
    def from_blend(blend: Blend) -> ScarletBlendData:
        """Deprecated: Convert a scarlet lite blend into a storage data model.

        Parameters
        ----------
        blend :
            The blend to convert.
        Returns
        -------
        result :
            The storage data model representing the blend.
        """
        return blend.to_data()


ScarletBlendData.register()


@migration(BLEND_TYPE, PRE_SCHEMA)
def _to_1_0_0(data: dict) -> dict:
    """Migrate a pre-schema blend to schema version 1.0.0

    Parameters
    ----------
    data :
        The data to migrate.

    Returns
    -------
    result :
        The migrated data.
    """
    # Support legacy models before metadata was used
    if "metadata" not in data and "psf" in data:
        data["metadata"] = {
            "psf": data["psf"],
            "psf_shape": data["psf_shape"],
            "bands": tuple(data["bands"]),
            "array" "_keys": ["psf"],
        }
    data["version"] = "1.0.0"
    return data


@migration(BLEND_TYPE, "1.0.0")
def _to_1_1_0(data: dict) -> dict:
    """Migrate a schema version 1.0.0 blend to schema version 1.1.0.

    Schema 1.0.0 stored the observed PSF as an array in the blend
    ``metadata``. Schema 1.1.0 stores it in the ``psf`` entry of the blend
    as an `ImagePsfData` dict.

    Parameters
    ----------
    data :
        The data to migrate.

    Returns
    -------
    result :
        The migrated data.
    """
    metadata = data.get("metadata")
    # Migrations run before ``decode_metadata``, so the array is still in
    # its encoded ``psf`` / ``psf_shape`` / ``psf_dtype`` form.
    if metadata and "psf" in metadata and "psf" in metadata.get("array_keys", []):
        shape = metadata.pop("psf_shape", None)
        if shape is None:
            shape = metadata.pop("psfShape", None)
        dtype = metadata.pop("psf_dtype", "float32")
        data["psf"] = {
            "psf_type": "image",
            "bands": list(metadata.get("bands", [])),
            "padding": 3,
            "version": "1.0.0",
            "dtype": dtype,
            "shape": shape,
            "data": metadata.pop("psf"),
        }
        array_keys = [key for key in metadata["array_keys"] if key != "psf"]
        if array_keys:
            metadata["array_keys"] = array_keys
        else:
            metadata.pop("array_keys", None)
    data["version"] = "1.1.0"
    return data
