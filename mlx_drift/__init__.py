"""MLX-Drift: NVMe-paged MoE inference for Apple Silicon Macs."""
from .engine import CACHE_DIR, Engine, Paged, system_memory
from .ergo_ops import (
    Had64QuantizedLinear,
    PromptNGramDrafter,
    CrossTokenizerDrafter,
    ErgoDSparkMLX,
    routed_relu2_down_sparse,
    shared_relu2_down_4b_sparse,
    routed_input_sparse_up_mxfp4,
)

__all__ = [
    "Engine",
    "Paged",
    "CACHE_DIR",
    "system_memory",
    "Had64QuantizedLinear",
    "PromptNGramDrafter",
    "CrossTokenizerDrafter",
    "ErgoDSparkMLX",
    "routed_relu2_down_sparse",
    "shared_relu2_down_4b_sparse",
    "routed_input_sparse_up_mxfp4",
]
__version__ = "0.5.0"
