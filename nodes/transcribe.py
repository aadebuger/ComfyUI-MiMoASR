"""MiMoASRTranscribe — run MiMo-V2.5-ASR on an audio input."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ._types import CATEGORY, LANGUAGE_TAGS, MIMO_ASR_MODEL


def _audio_dict_to_wav(audio: dict, out_path: Path) -> None:
    """Persist a ComfyUI AUDIO dict to a wav file on disk.

    AUDIO is `{"waveform": Tensor[B, C, N], "sample_rate": int}`.
    We squeeze the batch axis and pick channel 0 if multi-channel — the
    upstream MimoAudio pipeline expects a mono 16k-style waveform but
    handles its own resampling internally.
    """
    import torch  # noqa: F401  (kept local — heavy import)
    import torchaudio

    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])

    if waveform.ndim == 3:
        # [B, C, N] → [C, N] (take first item in batch)
        waveform = waveform[0]
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    # MimoAudio expects 16 kHz mono internally; downmix to mono here and
    # leave resampling to the model's own preprocessing.
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # torchaudio.save needs a float CPU tensor.
    waveform = waveform.detach().to("cpu").float()
    torchaudio.save(str(out_path), waveform, sample_rate)


class MiMoASRTranscribe:
    """Transcribe an AUDIO input using a loaded MiMo-V2.5-ASR model.

    Supports automatic language detection (recommended for code-switched
    speech) or explicit Chinese / English language tags. Punctuation is
    produced natively by the model — no post-processing needed.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (MIMO_ASR_MODEL,),
                "audio": ("AUDIO",),
                "language": (
                    list(LANGUAGE_TAGS.keys()),
                    {
                        "default": "Auto",
                        "tooltip": "Auto = automatic language detection "
                                   "(recommended for code-switched speech).",
                    },
                ),
            },
            "optional": {
                "keep_temp_file": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "If True, keep the intermediate wav file "
                                   "(useful for debugging).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "transcribe"
    CATEGORY = CATEGORY
    OUTPUT_NODE = False

    def transcribe(
        self,
        model: dict,
        audio: dict,
        language: str = "Auto",
        keep_temp_file: bool = False,
    ):
        if not isinstance(model, dict) or "model" not in model:
            raise RuntimeError(
                "MiMoASRTranscribe got an invalid model bundle. "
                "Connect the `model` output of MiMoASRLoader."
            )
        if not isinstance(audio, dict) or "waveform" not in audio:
            raise RuntimeError(
                "MiMoASRTranscribe expected a ComfyUI AUDIO dict on `audio` "
                "(connect a LoadAudio node)."
            )

        audio_tag = LANGUAGE_TAGS.get(language, "")
        mimo = model["model"]

        # MimoAudio.asr_sft takes a file path, so dump the waveform to a tempfile.
        fd, tmp_path = tempfile.mkstemp(prefix="mimoasr_", suffix=".wav")
        os.close(fd)
        tmp = Path(tmp_path)

        try:
            _audio_dict_to_wav(audio, tmp)
            print(f"[MiMoASRTranscribe] Transcribing {tmp} (lang={language!r})")
            text = mimo.asr_sft(str(tmp), audio_tag=audio_tag)
            if text is None:
                text = ""
            text = str(text).strip()
            print(f"[MiMoASRTranscribe] {len(text)} chars produced.")
            return (text,)
        finally:
            if not keep_temp_file:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    pass
