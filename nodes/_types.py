"""Shared types and constants for ComfyUI-MiMoASR."""

# ComfyUI custom type name for the MiMo model bundle returned by the loader.
MIMO_ASR_MODEL = "MIMO_ASR_MODEL"

# Language tags accepted by MimoAudio.asr_sft(audio_tag=...).
LANGUAGE_TAGS = {
    "Auto": "",
    "Chinese": "<chinese>",
    "English": "<english>",
}

# Node category shown in the ComfyUI search bar.
CATEGORY = "🎯 MiMo ASR"

# Env var the loader falls back to when `repo_path` is left blank in the node UI.
# Should point at a local clone of https://github.com/XiaomiMiMo/MiMo-V2.5-ASR
ENV_REPO_PATH = "MIMO_ASR_REPO"
