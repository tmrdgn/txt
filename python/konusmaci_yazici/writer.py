"""Dökümü dosyalara yazar: okunabilir .txt ve makine için .jsonl"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path


class TranscriptWriter:
    def __init__(self, base_path: str | Path, started_at: datetime | None = None,
                 merge_gap_s: float = 2.0):
        base = Path(base_path)
        base.parent.mkdir(parents=True, exist_ok=True)
        self.txt_path = base.with_suffix(".txt")
        self.jsonl_path = base.with_suffix(".jsonl")
        self.started_at = started_at or datetime.now()
        self.merge_gap = merge_gap_s
        self._txt = open(self.txt_path, "a", encoding="utf-8")
        self._jsonl = open(self.jsonl_path, "a", encoding="utf-8")
        self._last_speaker: str | None = None
        self._last_end = -1e9
        self._txt.write(f"# Döküm başlangıcı: {self.started_at:%Y-%m-%d %H:%M:%S}\n\n")
        self._txt.flush()

    def _clock(self, t: float) -> str:
        return (self.started_at + timedelta(seconds=t)).strftime("%H:%M:%S")

    def write(self, speaker: str, text: str, start: float, end: float,
              similarity: float | None = None) -> str:
        if not text:
            return ""
        rec = {"speaker": speaker, "start": round(start, 2), "end": round(end, 2),
               "clock": self._clock(start), "text": text}
        if similarity is not None:
            rec["similarity"] = round(similarity, 3)
        self._jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._jsonl.flush()

        # Aynı kişi kısa aralıkla devam ediyorsa aynı satıra ekle
        if speaker == self._last_speaker and start - self._last_end <= self.merge_gap:
            line = " " + text
            self._txt.write(line)
        else:
            prefix = "\n" if self._last_speaker is not None else ""
            line = f"{prefix}[{self._clock(start)}] {speaker}: {text}"
            self._txt.write(line)
        self._txt.flush()
        self._last_speaker, self._last_end = speaker, end
        return line

    def close(self) -> None:
        self._txt.write("\n")
        self._txt.close()
        self._jsonl.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
