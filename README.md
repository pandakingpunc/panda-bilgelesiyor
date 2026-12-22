# Mustilico 2.0

> [!NOTE]
> **Bu ciddi bir üretim modeli değildir!**
>
> Mustilico 2.0, **521 örneklik** küçük bir veri setiyle tek bir **RTX 4060 (8 GB)** ekran kartında 10 dakikada eğitilmiş, eğlencelik ve deneysel bir yerel **Qwen3-1.7B LoRA** denemesidir. Hata yapar, yer yer komik saçmalar ve büyük dil modelleriyle yarışmak gibi bir iddiası yoktur.

## Nedir bu?

Mustilico'nun hikâyesi 2 Ekim 2026'da 80 örneklik ilk yerel QLoRA denemesiyle (Mustilico 1.0) başladı; o ilk deneme kapalı önizleme çıktıları içerdiği için hiç yayınlanmadı.

**Mustilico 2.0**, aynı 1,7B taban modeli ([`unsloth/Qwen3-1.7B-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit)) üzerine, daha önce Hugging Face'te yayınlanmış açık [`pandakingpunc/turkce-distil-sohbet`](https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet) (509 örnek) veri seti ve 12 ek kimlik/sohbet örneğiyle yeniden eğitilmiş sürümüdür.

Hugging Face'e ayrıca yüklemek yerine yalnızca **34,9 MB**'lık LoRA adaptörü doğrudan bu GitHub deposunda paylaşılmaktadır.

## Eğitim Özeti

| Özellik | Değer |
| --- | --- |
| Taban model | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` (Qwen3-1.7B) |
| Yöntem | 4-bit QLoRA (`r=8`, `lora_alpha=16`, tüm attention + MLP katmanları) |
| Donanım | NVIDIA GeForce RTX 4060 (8 GB VRAM, `bf16`) |
| Veri | 521 örnek (467 eğitim / 54 doğrulama; %80 Türkçe, %20 İngilizce) |
| Maks. bağlam | 2.304 token (veri setindeki en uzun örnek 2.214 token — kesme yok) |
| Süre | 10 dk 32 sn (3 epoch, 177 adım) |
| Doğrulama kaybı (`eval_loss`) | `2.6733` (taban) → `1.5791` (ep. 1) → `1.5174` (ep. 2) → **`1.5157`** (ep. 3) |
| Adaptör ağırlık boyutu | **34,9 MB** (`adapter/adapter_model.safetensors`) |

## Gerçek Çıktı Örnekleri (İyisiyle Kötüsüyle)

Eğitim sonrası birkaç hızlı denemeden ham çıktılar:

- **Matematik (doğru):**
  - *Soru:* `Bir ürün 400 TLden %25 zamlandı, sonra yeni fiyatından %20 indirim yapıldı. Son fiyat kaç TL?`
  - *Mustilico 2.0:* `Zamlanan tutar: 400 × (1 + 25/100) = 400 × 1,25 = 500 TL` → `İndirim tutarı: 500 × (20/100) = 100 TL` → `Son fiyat: 500 − 100 = 400 TL`
- **Kimlik:**
  - *Soru:* `aga selam sen kimsin`
  - *Mustilico 2.0:* `Ben Mustilico 2.0, seni yardımcı olabilirim... Kontrol etmek istemiyorsan, "hadi" diyerek başlayabiliriz.`
- **Günlük sohbet (1.7B klasiği):**
  - *Soru:* `bugün canım sıkkın biraz muhabbet edek`
  - *Mustilico 2.0:* `Sıkkın bir gün için biraz mutlu olmak istiyorsan, biraz da kahve içip dışarıda biraz zaman ayırabilirsin... Biraz da hafif bir müzik dinle, biraz da gözümüze bak, biraz da sana bak.`

## Nasıl Çalıştırılır?

### 1. Ortamı kurun

CUDA destekli PyTorch + Unsloth kurulu bir Python ortamında:

```bash
pip install -r requirements.txt
```

### 2. Mustilico 2.0 ile sohbet edin

İlk çalıştırmada taban model (`unsloth/Qwen3-1.7B-unsloth-bnb-4bit`, ~1,3 GB) indirilir ve `adapter/` klasöründeki LoRA ağırlıkları üzerine yüklenir:

```bash
python sohbet.py
```

Komutlar: `/yeni` yeni sohbet başlatır, `/cik` uygulamayı kapatır.

Taban model ile Mustilico 2.0'ı yan yana görmek için:

```bash
python sohbet.py --test
```

### 3. Sıfırdan yeniden eğitmek isterseniz

```bash
python veri_hazirla.py
python egit.py
```

`veri_hazirla.py`, Hugging Face üzerinden `pandakingpunc/turkce-distil-sohbet` veri setini çeker, `data/kimlik_ek.jsonl` içindeki 12 örneği ekler ve 90/10 katmanlı bölme oluşturur.

## Depo Yapısı

- `adapter/` — Eğitilmiş LoRA adaptörü (`adapter_model.safetensors`, `adapter_config.json`, tokenizer dosyaları)
- `data/kimlik_ek.jsonl` — 12 adet Mustilico 2.0 kimlik ve sohbet örneği
- `data/ozet.json` — Eğitim/doğrulama dağılım özeti
- `reports/egitim_ozeti.json` — Epoch bazlı `eval_loss` ve eğitim günlüğü
- `veri_hazirla.py`, `egit.py`, `sohbet.py` — Veri hazırlama, eğitim ve sohbet betikleri

## Lisans ve Atıflar

- **Kodlar:** [`MIT`](LICENSE) — Copyright (c) 2026 Mustafa Karatüm.
- **LoRA adaptör ağırlıkları (`adapter/`):** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa-4.0/) (ticari olmayan kullanım, atıf ve aynı lisansla paylaşım).
- **Taban model:** [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0) / [unsloth/Qwen3-1.7B-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit).
- **Eğitim verisi:** [`pandakingpunc/turkce-distil-sohbet`](https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet) (MIT; örnekler DeepSeek v4.1 Flash, MiMo v2.6 Pro ve Kimi K3.1 Pro çıktılarıdır — ticari bir kullanım düşünüyorsanız öğretmen modellerin şartlarını ayrıca kontrol edin).
