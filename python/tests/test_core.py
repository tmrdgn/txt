import json

import numpy as np

from konusmaci_yazici.segmenter import FRAME_SAMPLES, SAMPLE_RATE, Segmenter
from konusmaci_yazici.speakers import SpeakerRegistry
from konusmaci_yazici.writer import TranscriptWriter


def _voice(rng, base, noise=0.15):
    return base + rng.normal(0, noise, base.shape)


def test_registry_separates_and_groups_speakers():
    rng = np.random.default_rng(0)
    a, b, c = (rng.normal(size=192) for _ in range(3))
    reg = SpeakerRegistry(threshold=0.55)
    order = [a, b, a, c, b, a, c, c, b]
    names = [reg.identify(_voice(rng, v))[0] for v in order]
    assert names == ["Konuşmacı 1", "Konuşmacı 2", "Konuşmacı 1", "Konuşmacı 3",
                     "Konuşmacı 2", "Konuşmacı 1", "Konuşmacı 3", "Konuşmacı 3",
                     "Konuşmacı 2"]


def test_enrolled_name_is_used():
    rng = np.random.default_rng(1)
    ahmet = rng.normal(size=192)
    reg = SpeakerRegistry()
    reg.enroll("Ahmet", [_voice(rng, ahmet) for _ in range(3)])
    name, _ = reg.identify(_voice(rng, ahmet))
    assert name == "Ahmet"
    name2, _ = reg.identify(rng.normal(size=192))
    assert name2 == "Konuşmacı 1"


def test_short_clip_does_not_create_new_speaker():
    rng = np.random.default_rng(2)
    reg = SpeakerRegistry()
    reg.identify(rng.normal(size=192))
    name, _ = reg.identify(rng.normal(size=192), duration=0.5)
    assert name == "Konuşmacı 1" and len(reg.speakers) == 1


def test_registry_save_load_only_enrolled(tmp_path):
    rng = np.random.default_rng(3)
    reg = SpeakerRegistry()
    reg.enroll("Ayşe", [rng.normal(size=192)])
    reg.identify(rng.normal(size=192))
    p = tmp_path / "p.json"
    reg.save(p)
    r2 = SpeakerRegistry()
    r2.load(p)
    assert [s.name for s in r2.speakers] == ["Ayşe"]


def test_segmenter_splits_on_silence():
    # enerji tabanlı sahte VAD
    seg = Segmenter(lambda f: float(np.abs(f).mean()) > 0.05, silence_end_s=0.3)
    sil = np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.float32)
    tone = 0.3 * np.sin(np.linspace(0, 2000, SAMPLE_RATE)).astype(np.float32)
    audio = np.concatenate([sil, tone, sil, tone[: SAMPLE_RATE // 2], sil])
    utts = list(seg.process(audio))
    assert len(utts) == 2
    assert abs(utts[0].start - 0.6) < 0.35 and abs(utts[0].duration - 1.0) < 0.4
    assert utts[1].start > utts[0].end


def test_segmenter_max_length():
    seg = Segmenter(lambda f: True, max_utt_s=2.0)
    audio = np.ones(5 * SAMPLE_RATE, dtype=np.float32) * 0.1
    utts = list(seg.process(audio))
    assert len(utts) >= 2
    assert all(u.duration <= 2.05 for u in utts)


def test_writer_merges_same_speaker(tmp_path):
    w = TranscriptWriter(tmp_path / "d")
    w.write("Ahmet", "Merhaba.", 0, 1)
    w.write("Ahmet", "Nasılsın?", 1.5, 2.5)
    w.write("Ayşe", "İyiyim.", 3, 4)
    w.close()
    txt = (tmp_path / "d.txt").read_text(encoding="utf-8")
    body = [l for l in txt.splitlines() if l.startswith("[")]
    assert len(body) == 2
    assert body[0].endswith("Ahmet: Merhaba. Nasılsın?")
    assert "Ayşe: İyiyim." in body[1]
    recs = [json.loads(l) for l in (tmp_path / "d.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["speaker"] for r in recs] == ["Ahmet", "Ahmet", "Ayşe"]
