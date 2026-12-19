"""Konuşmayı metne çevirir (faster-whisper)."""
from __future__ import annotations

import numpy as np


class Transcriber:
    def __init__(self, model_size: str = "small", language: str | None = "tr",
                 device: str = "auto", compute_type: str = "auto"):
        from faster_whisper import WhisperModel
        if compute_type == "auto":
            compute_type = "int8"
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.language = language

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            np.asarray(audio, dtype=np.float32),
            language=self.language,
            beam_size=5,
            vad_filter=False,          # VAD'i biz zaten yaptık
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()
