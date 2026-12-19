"""Ses akışını konuşma parçalarına (cümle/söz) böler.

WebRTC VAD ile her 30 ms'lik çerçevenin konuşma olup olmadığına bakılır.
Konuşma başlayınca biriktirilir; belirli bir süre sessizlik olunca ya da
parça çok uzayınca bir "söz" olarak dışarı verilir.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480


@dataclass
class Utterance:
    audio: np.ndarray   # float32, 16 kHz mono
    start: float        # akış başından itibaren saniye
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def webrtc_vad(aggressiveness: int = 2) -> Callable[[np.ndarray], bool]:
    import webrtcvad
    vad = webrtcvad.Vad(aggressiveness)

    def is_speech(frame: np.ndarray) -> bool:
        pcm = (np.clip(frame, -1, 1) * 32767).astype(np.int16).tobytes()
        return vad.is_speech(pcm, SAMPLE_RATE)

    return is_speech


class Segmenter:
    def __init__(self, is_speech: Callable[[np.ndarray], bool],
                 silence_end_s: float = 0.7, max_utt_s: float = 15.0,
                 min_utt_s: float = 0.4, pre_roll_s: float = 0.3,
                 start_frames: int = 3):
        self.is_speech = is_speech
        self.silence_end = int(silence_end_s * 1000 / FRAME_MS)
        self.max_frames = int(max_utt_s * 1000 / FRAME_MS)
        self.min_frames = int(min_utt_s * 1000 / FRAME_MS)
        self.start_frames = start_frames
        self.pre_roll: deque[np.ndarray] = deque(maxlen=int(pre_roll_s * 1000 / FRAME_MS))
        self._buf: list[np.ndarray] = []
        self._in_speech = False
        self._silence = 0
        self._voiced_run = 0
        self._frame_idx = 0
        self._start_idx = 0

    def _t(self, idx: int) -> float:
        return idx * FRAME_MS / 1000

    def _emit(self) -> Utterance | None:
        frames = self._buf
        # sondaki sessizliği kırp
        if self._silence:
            frames = frames[: len(frames) - self._silence] or frames
        utt = None
        if len(frames) >= self.min_frames:
            start = self._start_idx
            utt = Utterance(np.concatenate(frames), self._t(start),
                            self._t(start + len(frames)))
        self._buf, self._in_speech, self._silence, self._voiced_run = [], False, 0, 0
        return utt

    def push(self, frame: np.ndarray) -> Utterance | None:
        """Tek bir 30 ms çerçeve ver; söz tamamlandıysa Utterance döner."""
        speech = self.is_speech(frame)
        idx = self._frame_idx
        self._frame_idx += 1
        out = None

        if not self._in_speech:
            self._voiced_run = self._voiced_run + 1 if speech else 0
            self.pre_roll.append(frame)
            if self._voiced_run >= self.start_frames:
                self._in_speech = True
                self._buf = list(self.pre_roll)
                self._start_idx = idx + 1 - len(self._buf)
                self.pre_roll.clear()
                self._silence = 0
            return None

        self._buf.append(frame)
        self._silence = 0 if speech else self._silence + 1
        if self._silence >= self.silence_end or len(self._buf) >= self.max_frames:
            out = self._emit()
        return out

    def flush(self) -> Utterance | None:
        return self._emit() if self._in_speech else None

    def process(self, audio: np.ndarray) -> Iterator[Utterance]:
        """Tüm bir ses dizisini (dosya modu) işler."""
        for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            u = self.push(audio[i:i + FRAME_SAMPLES])
            if u is not None:
                yield u
        u = self.flush()
        if u is not None:
            yield u
