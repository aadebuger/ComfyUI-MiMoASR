"""MiMoASRLoader — load the MiMo-V2.5-ASR model + audio tokenizer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ._types import CATEGORY, ENV_REPO_PATH, MIMO_ASR_MODEL

# Process-wide cache so reruns of the same workflow don't reload the 8B model.
_MODEL_CACHE: dict[str, dict] = {}


def _resolve_repo_path(repo_path: str) -> str:
    """Return the resolved repo path, or raise with a useful error."""
    candidate = repo_path.strip() or os.environ.get(ENV_REPO_PATH, "").strip()
    if not candidate:
        raise RuntimeError(
            "MiMo ASR repo path is empty. Either:\n"
            "  1. Set the `repo_path` field on the MiMoASRLoader node, OR\n"
            f"  2. Set the {ENV_REPO_PATH} env var before launching ComfyUI.\n\n"
            "The path must point to a local clone of:\n"
            "  https://github.com/XiaomiMiMo/MiMo-V2.5-ASR\n"
            "i.e. the directory that contains the `src/mimo_audio/` folder."
        )

    repo = Path(candidate).expanduser().resolve()
    src_dir = repo / "src" / "mimo_audio"
    if not src_dir.is_dir():
        raise RuntimeError(
            f"Did not find `src/mimo_audio/` under {repo}.\n"
            "Make sure repo_path points at the root of the MiMo-V2.5-ASR repo "
            "(the folder containing `run_mimo_asr.py` and the `src/` directory)."
        )

    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return repo_str


class MiMoASRLoader:
    """Load Xiaomi MiMo-V2.5-ASR (8B) and its audio tokenizer.

    The MimoAudio class is not pip-installable, so this node sources it
    from a local clone of the upstream repo. Loading takes ~30-60 s on a
    3090 and consumes ~16 GB of VRAM — the result is cached by
    (model_path, tokenizer_path, repo_path) so subsequent nodes reuse it.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": (
                    "STRING",
                    {
                        "default": "./models/MiMo-V2.5-ASR",
                        "multiline": False,
                        "tooltip": "Local path to the MiMo-V2.5-ASR weights "
                                   "(downloaded from XiaomiMiMo/MiMo-V2.5-ASR).",
                    },
                ),
                "tokenizer_path": (
                    "STRING",
                    {
                        "default": "./models/MiMo-Audio-Tokenizer",
                        "multiline": False,
                        "tooltip": "Local path to the MiMo-Audio-Tokenizer "
                                   "(downloaded from XiaomiMiMo/MiMo-Audio-Tokenizer).",
                    },
                ),
                "repo_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": f"Path to a clone of XiaomiMiMo/MiMo-V2.5-ASR "
                                   f"(the folder containing src/mimo_audio/). "
                                   f"Leave blank to read from the {ENV_REPO_PATH} env var.",
                    },
                ),
            },
            "optional": {
                "force_reload": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Bypass the in-memory model cache."},
                ),
            },
        }

    RETURN_TYPES = (MIMO_ASR_MODEL,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(
        self,
        model_path: str,
        tokenizer_path: str,
        repo_path: str,
        force_reload: bool = False,
    ):
        model_path = str(Path(model_path).expanduser())
        tokenizer_path = str(Path(tokenizer_path).expanduser())
        repo = _resolve_repo_path(repo_path)

        cache_key = f"{model_path}|{tokenizer_path}|{repo}"
        if not force_reload and cache_key in _MODEL_CACHE:
            return (_MODEL_CACHE[cache_key],)

        # Lazy import — only after sys.path is patched and only when loading
        # is actually requested. Avoids importing torch/transformers at
        # ComfyUI startup.
        from src.mimo_audio.mimo_audio import MimoAudio  # type: ignore

        if not Path(model_path).is_dir():
            raise RuntimeError(
                f"MiMo-V2.5-ASR model path does not exist: {model_path}\n"
                "Download with:\n"
                "  hf download XiaomiMiMo/MiMo-V2.5-ASR "
                f"--local-dir {model_path}"
            )
        if not Path(tokenizer_path).is_dir():
            raise RuntimeError(
                f"MiMo-Audio-Tokenizer path does not exist: {tokenizer_path}\n"
                "Download with:\n"
                "  hf download XiaomiMiMo/MiMo-Audio-Tokenizer "
                f"--local-dir {tokenizer_path}"
            )

        print(f"[MiMoASRLoader] Loading MiMo-V2.5-ASR from {model_path}")
        print(f"[MiMoASRLoader] Loading audio tokenizer from {tokenizer_path}")
        # Upstream's run_mimo_asr.py uses positional args. The HF README shows
        # kwargs that don't match the actual __init__ signature — call by
        # position to stay compatible with both old and new upstream commits.
        model = MimoAudio(model_path, tokenizer_path)

        bundle = {
            "model": model,
            "model_path": model_path,
            "tokenizer_path": tokenizer_path,
            "repo_path": repo,
        }
        _MODEL_CACHE[cache_key] = bundle
        print("[MiMoASRLoader] Model ready.")
        return (bundle,)

    @classmethod
    def IS_CHANGED(cls, model_path, tokenizer_path, repo_path, force_reload=False):
        # When force_reload is on, return a sentinel that always differs.
        if force_reload:
            return float("NaN")
        return f"{model_path}|{tokenizer_path}|{repo_path}"
