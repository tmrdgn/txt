"""Konuşmacı tanıma: ses parçalarından gömme (embedding) çıkarır ve
kimin konuştuğunu kosinüs benzerliğiyle belirler.

- Daha önce kayıt edilmiş (isimli) konuşmacılar önce denenir.
- Hiçbirine yeterince benzemiyorsa yeni bir "Konuşmacı N" açılır.
- Her eşleşmede konuşmacının ortalama ses izi güncellenir, böylece
  sohbet ilerledikçe ayırt etme daha iyi hale gelir.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


@dataclass
class Speaker:
    name: str
    centroid: np.ndarray
    count: int = 1
    enrolled: bool = False  # isimle önceden kaydedildi mi

    def update(self, emb: np.ndarray, max_count: int = 50) -> None:
        # Hareketli ortalama; max_count ile eski verinin ağırlığı sınırlanır
        c = min(self.count, max_count)
        self.centroid = _normalize(self.centroid * c + emb)
        self.count += 1


@dataclass
class SpeakerRegistry:
    threshold: float = 0.55        # bu değerin altında "yeni konuşmacı"
    enrolled_threshold: float = 0.50
    min_new_seconds: float = 1.0   # çok kısa parçadan yeni konuşmacı açma
    speakers: list[Speaker] = field(default_factory=list)
    _next_id: int = 1

    # ---- eşleştirme -------------------------------------------------
    def identify(self, emb: np.ndarray, duration: float = 10.0) -> tuple[str, float]:
        """Gömmeyi bir konuşmacıya atar. (isim, benzerlik) döner."""
        emb = _normalize(emb)
        best, best_sim = None, -1.0
        for spk in self.speakers:
            sim = float(np.dot(spk.centroid, emb))
            if sim > best_sim:
                best, best_sim = spk, sim

        if best is not None:
            limit = self.enrolled_threshold if best.enrolled else self.threshold
            if best_sim >= limit:
                best.update(emb)
                return best.name, best_sim
            # Kısa parçalar güvenilmez: yeni kişi açmak yerine en yakına ver
            if duration < self.min_new_seconds:
                return best.name, best_sim

        name = f"Konuşmacı {self._next_id}"
        self._next_id += 1
        self.speakers.append(Speaker(name=name, centroid=emb))
        return name, 1.0

    # ---- isimli kayıt ------------------------------------------------
    def enroll(self, name: str, embeddings: list[np.ndarray]) -> None:
        cent = _normalize(np.mean([_normalize(e) for e in embeddings], axis=0))
        for spk in self.speakers:
            if spk.name == name:
                spk.centroid, spk.enrolled = cent, True
                return
        self.speakers.append(Speaker(name=name, centroid=cent,
                                     count=len(embeddings), enrolled=True))

    def rename(self, old: str, new: str) -> bool:
        for spk in self.speakers:
            if spk.name == old:
                spk.name = new
                spk.enrolled = True
                return True
        return False

    # ---- kalıcılık ---------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {
            "next_id": self._next_id,
            "speakers": [
                {"name": s.name, "centroid": s.centroid.tolist(),
                 "count": s.count, "enrolled": s.enrolled}
                for s in self.speakers
            ],
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def load(self, path: str | Path, only_enrolled: bool = True) -> None:
        p = Path(path)
        if not p.exists():
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        for s in data.get("speakers", []):
            if only_enrolled and not s.get("enrolled"):
                continue
            self.speakers.append(Speaker(
                name=s["name"], centroid=_normalize(np.array(s["centroid"])),
                count=s.get("count", 1), enrolled=s.get("enrolled", False)))
        if not only_enrolled:
            self._next_id = data.get("next_id", self._next_id)


class EmbeddingModel:
    """SpeechBrain ECAPA-TDNN ile 192 boyutlu konuşmacı gömmesi üretir."""

    def __init__(self, device: str = "cpu"):
        import torch  # noqa: F401  (ağır bağımlılıklar burada yüklenir)
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # eski speechbrain sürümleri
            from speechbrain.pretrained import EncoderClassifier
        self._torch = __import__("torch")
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(Path.home() / ".cache" / "konusmaci_yazici" / "ecapa"),
            run_opts={"device": device},
        )

    def embed(self, audio: np.ndarray) -> np.ndarray:
        """audio: 16 kHz, mono, float32 [-1, 1]"""
        t = self._torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        with self._torch.no_grad():
            e = self.model.encode_batch(t)
        return e.squeeze().cpu().numpy()
