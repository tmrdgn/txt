# Textçevirici – Konuşmacı Yazıcı

Ortam sesini dinler, konuşulanları **kişi bazında ayırt ederek** yazıya döker.

- **`index.html`**: iPhone/Safari'de çalışan web sürümü. Ses telefondan hiç çıkmaz; Whisper (yazıya dökme) ve WavLM (kişi ayırt etme) tarayıcıda çalışır. İlk açılışta ~150 MB model indirilir, sonra önbellekte kalır.
- **`python/`**: Bilgisayar (Mac/Windows/Linux) sürümü; daha doğru kişi ayrımı, kayıtlı dosya desteği. Ayrıntılar: [python/README.md](python/README.md)

## iPhone'da açmak

Mikrofon izni için sayfa https adresinden açılmalı:

1. Depo → **Settings → Pages** → *Source: Deploy from a branch*, *Branch: main*, klasör */ (root)* → **Save**
2. Birkaç dakika sonra: `https://tmrdgn.github.io/txt/`
3. Safari'de açın → Paylaş → **Ana Ekrana Ekle**

Not: Konuşmalar her durumda yalnızca telefonda kalır.

## Kullanım

1. **Başlat** → konuşmalar kişi kişi yazılır. Kişiler sesinden otomatik ayırt edilir, dil de otomatik algılanır; önceden tanıtmaya gerek yok. İsterseniz bir kişinin etiketine dokunup isim verin.
2. Ekran açık ve Safari önde kalmalı (iPhone arka planda mikrofonu kapatır).
3. **İndir** ile döküm .txt olarak kaydedilir/paylaşılır.
