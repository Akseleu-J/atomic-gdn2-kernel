"""atomic_gdn2 — Gated DeltaNet-2 with Block-Local Rescaling Pallas kernels (TPU v5e)."""
from importlib.metadata import PackageNotFoundError as _PkgNotFound
from importlib.metadata import version as _version

from .config import PRESETS, PROD, BLRConfig, make_cfg
from .inference import LayerInputs, check_document_boundaries, chunk_forward_inference, cu_seqlens_to_segment_ids, decode_step
from .pipeline import make_blr_trainable

try:
    __version__ = _version("atomic-gdn2-kernels")
except _PkgNotFound:
    __version__ = "0.4.0.dev0"

__all__ = [
    "BLRConfig", "make_cfg", "PROD", "PRESETS", "make_blr_trainable",
    "decode_step", "chunk_forward_inference", "LayerInputs",
    "check_document_boundaries", "cu_seqlens_to_segment_ids", "__version__",
]
