"""Komut satırı arayüzü.

    konusmaci-yazici canli                  # mikrofonu dinle, yaz
    konusmaci-yazici dosya toplanti.m4a     # kayıtlı ses dosyasını dök
    konusmaci-yazici kaydet Ahmet           # Ahmet'in sesini mikrofondan tanıt
    konusmaci-yazici tanit-klasor konusmacilar/   # Ahmet.wav, Ayse.wav ... dosyalarından
    konusmaci-yazici isimlendir "Konuşmacı 1" Ahmet
    konusmaci-yazici cihazlar               # mikrofon listesini göster
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .segmenter import FRAME_SAMPLES, SAMPLE_RATE, Segmenter, webrtc_vad
from .speakers import SpeakerRegistry

DEFAULT_PROFILES = Path.home() / ".konusmaci_yazici" / "konusmacilar.json"


def load_audio(path: str) -> np.ndarray:
    """Her türlü ses/video dosyasını 16 kHz mono float32'ye çevirir."""
    from faster_whisper.audio import decode_audio
    return decode_audio(path, sampling_rate=SAMPLE_RATE)


def _out_base(args, default_name: str) -> Path:
    if args.cikti:
        return Path(args.cikti)
    return Path("dokumler") / default_name


def _build(args, started_at: datetime, out_base: Path):
    from .pipeline import Pipeline
    from .speakers import EmbeddingModel
    from .transcriber import Transcriber
    from .writer import TranscriptWriter

    print("Modeller yükleniyor (ilk seferde indirilir)...")
    registry = SpeakerRegistry(threshold=args.esik)
    registry.load(args.profiller)
    if registry.speakers:
        print("Tanınan kişiler:", ", ".join(s.name for s in registry.speakers))
    pipe = Pipeline(
        transcriber=Transcriber(args.model, language=args.dil or None, device=args.cihaz),
        embedder=EmbeddingModel(device="cuda" if args.cihaz == "cuda" else "cpu"),
        registry=registry,
        writer=TranscriptWriter(out_base, started_at=started_at),
    )
    return pipe


def cmd_live(args) -> None:
    import sounddevice as sd
    from .pipeline import BackgroundPipeline

    started = datetime.now()
    base = _out_base(args, f"dokum_{started:%Y%m%d_%H%M%S}")
    pipe = _build(args, started, base)
    bg = BackgroundPipeline(pipe)
    seg = Segmenter(webrtc_vad(args.vad), silence_end_s=args.sessizlik)

    import queue
    frames: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, n, t, status):
        frames.put(indata[:, 0].copy())

    print(f"Dinleniyor... Durdurmak için Ctrl+C.  Çıktı: {pipe.writer.txt_path}")
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=FRAME_SAMPLES, device=args.mikrofon,
                            callback=callback):
            while True:
                utt = seg.push(frames.get())
                if utt is not None:
                    bg.submit(utt)
    except KeyboardInterrupt:
        print("\nDurduruluyor, kalan parçalar işleniyor...")
    finally:
        last = seg.flush()
        if last is not None:
            bg.submit(last)
        bg.close()
        pipe.writer.close()
        _save_session(pipe.registry, args)
        print(f"Kaydedildi: {pipe.writer.txt_path}")


def cmd_file(args) -> None:
    src = Path(args.dosya)
    started = datetime.fromtimestamp(src.stat().st_mtime) if args.saat_dosyadan else \
        datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    base = _out_base(args, src.stem)
    audio = load_audio(str(src))
    print(f"Ses süresi: {len(audio) / SAMPLE_RATE / 60:.1f} dk")

    if args.pyannote:
        _file_pyannote(args, audio, started, base)
        return

    pipe = _build(args, started, base)
    seg = Segmenter(webrtc_vad(args.vad), silence_end_s=args.sessizlik)
    for utt in seg.process(audio):
        pipe.handle(utt)
    pipe.writer.close()
    _save_session(pipe.registry, args)
    print(f"Kaydedildi: {pipe.writer.txt_path}")


def _file_pyannote(args, audio, started, base) -> None:
    """Daha hassas ayrım: pyannote ile önce kim-ne-zaman, sonra metin."""
    import os
    import torch
    from pyannote.audio import Pipeline as PyannotePipeline
    from .transcriber import Transcriber
    from .writer import TranscriptWriter

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("pyannote için HF_TOKEN ortam değişkeni gerekli (README'ye bakın).")
    print("pyannote ile konuşmacılar ayrıştırılıyor...")
    dia = PyannotePipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                           use_auth_token=token)
    if args.cihaz == "cuda":
        dia.to(torch.device("cuda"))
    kw = {}
    if args.kisi_sayisi:
        kw["num_speakers"] = args.kisi_sayisi
    result = dia({"waveform": torch.from_numpy(audio).unsqueeze(0),
                  "sample_rate": SAMPLE_RATE}, **kw)
    tr = Transcriber(args.model, language=args.dil or None, device=args.cihaz)
    names: dict[str, str] = {}
    with TranscriptWriter(base, started_at=started) as w:
        for turn, _, label in result.itertracks(yield_label=True):
            if turn.duration < 0.3:
                continue
            names.setdefault(label, f"Konuşmacı {len(names) + 1}")
            chunk = audio[int(turn.start * SAMPLE_RATE):int(turn.end * SAMPLE_RATE)]
            text = tr.transcribe(chunk)
            if text:
                w.write(names[label], text, turn.start, turn.end)
                print(f"{names[label]}: {text}")
    print(f"Kaydedildi: {base.with_suffix('.txt')}")


def _save_session(registry: SpeakerRegistry, args) -> None:
    # Sadece isimli (kayıtlı) kişiler kalıcı olarak saklanır
    p = Path(args.profiller)
    p.parent.mkdir(parents=True, exist_ok=True)
    enrolled = SpeakerRegistry()
    enrolled.speakers = [s for s in registry.speakers if s.enrolled]
    if enrolled.speakers:
        enrolled.save(p)
    # Oturumdaki tüm konuşmacılar (isimlendirme için)
    registry.save(Path("dokumler") / "son_oturum_konusmacilar.json")


def cmd_enroll_mic(args) -> None:
    import sounddevice as sd
    from .speakers import EmbeddingModel

    emb = EmbeddingModel()
    print(f"{args.isim}, lütfen {args.sure} saniye boyunca doğal şekilde konuşun...")
    time.sleep(0.5)
    rec = sd.rec(int(args.sure * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                 channels=1, dtype="float32", device=args.mikrofon)
    sd.wait()
    audio = rec[:, 0]
    _enroll_audio(args, args.isim, audio, emb)


def _enroll_audio(args, name, audio, emb_model) -> None:
    # 3 sn'lik pencerelerden birden çok gömme -> daha sağlam profil
    win = 3 * SAMPLE_RATE
    chunks = [audio[i:i + win] for i in range(0, max(len(audio) - win, 0) + 1, win)] or [audio]
    embs = [emb_model.embed(c) for c in chunks if len(c) >= SAMPLE_RATE]
    reg = SpeakerRegistry()
    reg.load(args.profiller)
    reg.enroll(name, embs)
    Path(args.profiller).parent.mkdir(parents=True, exist_ok=True)
    reg.save(args.profiller)
    print(f"✓ {name} kaydedildi ({len(embs)} örnek).")


def cmd_enroll_dir(args) -> None:
    from .speakers import EmbeddingModel
    emb = EmbeddingModel()
    exts = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".webm"}
    files = sorted(p for p in Path(args.klasor).iterdir() if p.suffix.lower() in exts)
    if not files:
        sys.exit("Klasörde ses dosyası yok. Dosya adı kişinin adı olmalı: Ahmet.wav")
    for f in files:
        _enroll_audio(args, f.stem, load_audio(str(f)), emb)


def cmd_rename(args) -> None:
    reg = SpeakerRegistry()
    src = Path(args.oturum)
    reg.load(src, only_enrolled=False)
    if not reg.rename(args.eski, args.yeni):
        sys.exit(f"'{args.eski}' bulunamadı. Mevcut: {', '.join(s.name for s in reg.speakers)}")
    profiles = SpeakerRegistry()
    profiles.load(args.profiller)
    spk = next(s for s in reg.speakers if s.name == args.yeni)
    profiles.enroll(args.yeni, [spk.centroid])
    Path(args.profiller).parent.mkdir(parents=True, exist_ok=True)
    profiles.save(args.profiller)
    print(f"✓ '{args.eski}' artık '{args.yeni}' olarak tanınacak.")
    if args.dokum:
        _rename_in_transcripts(Path(args.dokum), args.eski, args.yeni)


def _rename_in_transcripts(base: Path, old: str, new: str) -> None:
    import json
    txt, jl = base.with_suffix(".txt"), base.with_suffix(".jsonl")
    if txt.exists():
        txt.write_text(txt.read_text(encoding="utf-8").replace(f"] {old}:", f"] {new}:"),
                       encoding="utf-8")
    if jl.exists():
        lines = []
        for line in jl.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("speaker") == old:
                rec["speaker"] = new
            lines.append(json.dumps(rec, ensure_ascii=False))
        jl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"✓ Döküm dosyaları güncellendi: {txt}")


def cmd_devices(args) -> None:
    import sounddevice as sd
    print(sd.query_devices())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="konusmaci-yazici",
                                description="Ortam sesini dinler, konuşmacıları ayırt ederek yazıya döker.")
    p.add_argument("--profiller", default=str(DEFAULT_PROFILES),
                   help="İsimli konuşmacı profillerinin saklandığı dosya")
    sub = p.add_subparsers(dest="komut", required=True)

    def common(sp):
        sp.add_argument("--model", default="small",
                        help="Whisper modeli: tiny, base, small, medium, large-v3 (büyük=daha doğru, daha yavaş)")
        sp.add_argument("--dil", default="", help="Konuşma dili, örn. tr. Varsayılan: otomatik algılanır")
        sp.add_argument("--cihaz", default="auto", choices=["auto", "cpu", "cuda"])
        sp.add_argument("--esik", type=float, default=0.55,
                        help="Konuşmacı benzerlik eşiği. Aynı kişi ikiye bölünüyorsa düşürün, "
                             "farklı kişiler karışıyorsa yükseltin.")
        sp.add_argument("--vad", type=int, default=2, choices=[0, 1, 2, 3],
                        help="Gürültü filtresi sertliği (3 = en sert)")
        sp.add_argument("--sessizlik", type=float, default=0.7,
                        help="Sözün bittiğini kabul etmek için sessizlik (sn)")
        sp.add_argument("--cikti", help="Çıktı dosyası (uzantısız). Varsayılan: dokumler/...")

    sp = sub.add_parser("canli", help="Mikrofonu canlı dinle")
    common(sp)
    sp.add_argument("--mikrofon", type=int, default=None, help="Mikrofon numarası (cihazlar komutu)")
    sp.set_defaults(func=cmd_live)

    sp = sub.add_parser("dosya", help="Ses/video dosyasını dök")
    common(sp)
    sp.add_argument("dosya")
    sp.add_argument("--pyannote", action="store_true",
                    help="Daha hassas konuşmacı ayrımı (HF_TOKEN gerekir)")
    sp.add_argument("--kisi-sayisi", type=int, help="Biliniyorsa konuşmacı sayısı (pyannote)")
    sp.add_argument("--saat-dosyadan", action="store_true",
                    help="Saatleri dosyanın tarihinden başlat")
    sp.set_defaults(func=cmd_file)

    sp = sub.add_parser("kaydet", help="Bir kişinin sesini mikrofondan tanıt")
    sp.add_argument("isim")
    sp.add_argument("--sure", type=int, default=15)
    sp.add_argument("--mikrofon", type=int, default=None)
    sp.set_defaults(func=cmd_enroll_mic)

    sp = sub.add_parser("tanit-klasor", help="Klasördeki Ad.wav dosyalarından kişileri tanıt")
    sp.add_argument("klasor")
    sp.set_defaults(func=cmd_enroll_dir)

    sp = sub.add_parser("isimlendir", help="'Konuşmacı 1' gibi birine isim ver")
    sp.add_argument("eski")
    sp.add_argument("yeni")
    sp.add_argument("--oturum", default="dokumler/son_oturum_konusmacilar.json")
    sp.add_argument("--dokum", help="İsmin değiştirileceği döküm dosyası (uzantısız)")
    sp.set_defaults(func=cmd_rename)

    sp = sub.add_parser("cihazlar", help="Mikrofonları listele")
    sp.set_defaults(func=cmd_devices)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
