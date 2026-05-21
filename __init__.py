"""ComfyUI-MiMoASR — Xiaomi MiMo-V2.5-ASR nodes for ComfyUI."""

from .nodes.loader import MiMoASRLoader
from .nodes.transcribe import MiMoASRTranscribe

NODE_CLASS_MAPPINGS = {
    "MiMoASRLoader": MiMoASRLoader,
    "MiMoASRTranscribe": MiMoASRTranscribe,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiMoASRLoader": "🎯 MiMo ASR Loader",
    "MiMoASRTranscribe": "🎯 MiMo ASR Transcribe",
}

WEB_DIRECTORY = None

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
