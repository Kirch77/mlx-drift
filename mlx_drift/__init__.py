"""MLX-Drift: NVMe-paged MoE inference for Apple Silicon Macs."""
from .engine import CACHE_DIR, Engine, Paged, system_memory

__all__ = ["Engine", "Paged", "CACHE_DIR", "system_memory"]
__version__ = "0.2.0"
