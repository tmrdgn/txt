# Konuşmacı Yazıcı

Ortam sesini (mikrofon) dinler, konuşulanları **kişi bazında ayırt ederek** yazıya döker ve bir dosyaya kaydeder. Kayıtlı ses/video dosyalarını da işleyebilir.

```
[14:45:12] Tumer: Biz de yürüyebiliriz, zamanımız var.
[14:45:16] Konuşmacı 2: Hava yağmurlu ama.
[14:45:19] Tumer: Şemsiye alırız.
```

Her şey **bilgisayarınızda, internete ses göndermeden** çalışır (modeller yalnızca ilk çalıştırmada indirilir).

## Nasıl çalışır

1. **Konuşma algılama (VAD):** Mikrofon sesi 30 ms'lik parçalara bölünür, sessizlik ve gürültü ayıklanır, her söz ayrı bir parça olur.
2. **Yazıya dökme:** Her parça [faster-whisper](https://github.com/SYSTRAN/faster-whisper) ile metne çevrilir (dil otomatik algılanır; sabitlemek için `--dil tr`).
3. **Kişi ayırt etme:** Her parçanın ses izi (SpeechBrain ECAPA konuşmacı gömmesi) çıkarılır ve daha önce duyulan seslerle karşılaştırılır. Tanıdık bir ses ise o kişiye, değilse yeni bir “Konuşmacı N”ye atanır. Sohbet ilerledikçe her kişinin ses izi güncellenir.
4. **İsimli kişiler (isteğe bağlı):** Önceden tanıtmak gerekmez; isterseniz tanıtarak dökümde doğrudan isimleriyle görünmelerini sağlayabilirsiniz.
5. **Çıktı:** `dokumler/` klasörüne okunabilir `.txt` ve zaman damgalı `.jsonl` dosyası yazılır. Dosya canlı güncellenir.

## Kurulum

Python 3.9+ gerekir. (Windows'ta ayrıca gerek yok; Linux'ta `sudo apt install libportaudio2`.)

```bash
git clone https://github.com/tmrdgn/txt.git
cd txt/python
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .
```

## Kullanım

### Canlı dinleme

```bash
konusmaci-yazici canli
```

Ctrl+C ile durdurun. Döküm `dokumler/dokum_TARİH_SAAT.txt` dosyasına yazılır.

Seçenekler:

| Seçenek | Açıklama |
|---|---|
| `--model medium` | Daha doğru metin (daha yavaş). `tiny`, `base`, `small` (varsayılan), `medium`, `large-v3` |
| `--esik 0.5` | Aynı kişi iki farklı konuşmacı olarak görünüyorsa **düşürün**; farklı kişiler karışıyorsa **yükseltin** (varsayılan 0.55) |
| `--mikrofon 2` | Belirli bir mikrofon (`konusmaci-yazici cihazlar` ile listeleyin) |
| `--cihaz cuda` | NVIDIA ekran kartı varsa çok daha hızlı |
| `--vad 3` | Gürültülü ortamda daha sert filtre |

### Kişileri önceden tanıtmak (isteğe bağlı)

Gerekmez; kişiler otomatik ayırt edilir. Yine de isimleriyle görünsünler isterseniz:

```bash
konusmaci-yazici kaydet Tumer          # 15 sn doğal konuşun
konusmaci-yazici kaydet Ayse --sure 20
```

ya da `konusmacilar/` klasörüne `Tumer.wav`, `Ayse.m4a` gibi (kişi başına 10–30 sn) dosyalar koyup:

```bash
konusmaci-yazici tanit-klasor konusmacilar/
```

Profiller `~/.konusmaci_yazici/konusmacilar.json` dosyasında saklanır ve sonraki tüm oturumlarda kullanılır.

### Sonradan isim vermek

Dökümde “Konuşmacı 2” diye geçen kişinin kim olduğunu öğrendiyseniz:

```bash
konusmaci-yazici isimlendir "Konuşmacı 2" Ayse --dokum dokumler/dokum_20261219_144500
```

Bu hem o dökümü düzeltir hem de Ayşe'yi bir sonraki sefere tanınır hale getirir.

### Kayıtlı dosya

```bash
konusmaci-yazici dosya toplanti.m4a
```

Daha hassas kişi ayrımı için (toplantı kayıtları gibi uzun dosyalarda önerilir) **pyannote** kullanılabilir:

```bash
pip install -e ".[pyannote]"
# https://huggingface.co/pyannote/speaker-diarization-3.1 sayfasında koşulları kabul edin,
# https://huggingface.co/settings/tokens adresinden bir token alın
export HF_TOKEN=hf_xxx          # Windows: set HF_TOKEN=hf_xxx
konusmaci-yazici dosya toplanti.m4a --pyannote --kisi-sayisi 3
```

## Çıktı biçimi

`.txt` — aynı kişinin art arda söyledikleri tek satırda birleşir:

```
[14:45:12] Tumer: Biz de yürüyebiliriz. Zamanımız var.
```

`.jsonl` — her söz bir satır:

```json
{"speaker": "Tumer", "start": 12.3, "end": 15.1, "clock": "14:45:12", "text": "Biz de yürüyebiliriz.", "similarity": 0.81}
```

## İpuçları ve sınırlar

- Mikrofonu konuşanların ortasına koyun; tek, kaliteli bir mikrofon (konferans mikrofonu) sonucu belirgin iyileştirir.
- Aynı anda konuşulan (üst üste binen) bölümler tek kişiye yazılır. Bu tür kayıtlarda dosya modunda `--pyannote` daha iyi sonuç verir.
- Çok kısa sözler (“evet”, “hı hı”) yeni kişi açmaz, en yakın sese atanır; bunlarda ara sıra hata olabilir.
- CPU'da `small` model gerçek zamanlıya yakın çalışır; yavaş kalırsa `--model base` kullanın.
- Ortamdaki kişilerin kaydedildiğini bilmesi ve onay vermesi gerekir; birçok ülkede izinsiz ses kaydı yasaktır.

## iPhone / Safari sürümü

Deponun kökündeki `index.html` dosyasıdır; ana README'ye bakın.

## Geliştirme

```bash
pip install -e ".[test]"
pytest
```
