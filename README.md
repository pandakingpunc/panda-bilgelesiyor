# 🐼 Panda Bilgeleşiyor (Model: Mustilico 2.0)

**[Panda Doğuyor](https://github.com/pandakingpunc/panda-doguyor), [Panda Çiziyor](https://github.com/pandakingpunc/panda-ciziyor) ve [Panda Çekiyor](https://github.com/pandakingpunc/panda-cekiyor)'un yeni kardeşi:**
Panda konuşmayı öğrendi, çizmeyi öğrendi, film çekmeyi öğrendi — şimdi de bilgeleşmeye çalışıyor. Bilgelik garanti edilmez.

Nasıl ki Claude'un içinde Opus, Gemini'nin içinde Neon varsa; **Panda Bilgeleşiyor** uygulamasının içinde de **Mustilico 2.0** modeli var.

> [!WARNING]
> **Megazeka serisinden farklıdır — aman ciddi işlerde kullanmayın!**
>
> Bu proje ciddi bir üretim modeli ya da görev-odaklı bir **Megazeka** modeli **değildir**. Veri setlerimizden [`pandakingpunc/turkce-distil-sohbet`](https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet) (509 örnek) + 12 kimlik örneği ile RTX 4060'ta 10 dakikada eğlence amaçlı eğitilmiş minik bir **Qwen3-1.7B QLoRA** denemesidir. Hata yapar, yer yer komik saçmalar. Gerçek Türkçe yazım/sayı/dikte/matematik modelleri için [**Megazeka Ailesi**](https://pandakingpunc.github.io/megazeka-site/)'ne bakın.

- **Hugging Face adaptörü:** https://huggingface.co/pandakingpunc/panda-bilgelesiyor-mustilico-2.0
- **Eğitim verisi:** https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet

## Nasıl Çalıştırılır?

CUDA destekli PyTorch + Unsloth kurulu bir Python ortamında:

```bash
pip install -r requirements.txt
```

### Tarayıcı uygulaması (**Panda Bilgeleşiyor**)

Ekstra web kütüphanesi gerekmez; tek komutla tarayıcıda sohbet arayüzünü açar ve arkada **Mustilico 2.0**'ı yükler:

```bash
python app.py
```

### Terminal sohbeti

```bash
python sohbet.py
```

Komutlar: `/yeni` yeni sohbet başlatır, `/cik` kapatır.

> Not: İlk çalıştırmada taban model (`unsloth/Qwen3-1.7B-unsloth-bnb-4bit`, ~1,3 GB) Hugging Face'ten indirilir ve `adapter/` klasöründeki **34,9 MB**'lık Mustilico 2.0 LoRA adaptörü üzerine takılır.

## Ne Var İçinde?

| Özellik | Değer |
| --- | --- |
| Uygulama / Seri | **Panda Bilgeleşiyor** (Panda serisi) |
| Model adı | **Mustilico 2.0** |
| Taban model | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` (Qwen3-1.7B) |
| Yöntem | 4-bit QLoRA (`r=8`, `lora_alpha=16`, tüm attention + MLP katmanları) |
| Donanım | NVIDIA GeForce RTX 4060 (8 GB VRAM, `bf16`) |
| Veri | 521 örnek (509 `turkce-distil-sohbet` + 12 Mustilico 2.0 kimlik/sohbet; 467 eğitim / 54 doğrulama) |
| Süre | 10 dk 32 sn (3 epoch, 177 adım, maks. 2.304 token — kesme yok) |
| Doğrulama kaybı (`eval_loss`) | `2.6733` (taban) → `1.5791` (ep. 1) → `1.5174` (ep. 2) → **`1.5157`** (ep. 3) |
| Adaptör ağırlığı | **34,9 MB** (`adapter/adapter_model.safetensors`) |

## İyisiyle Kötüsüyle Gerçek Çıktılar

Eğitim biter bitmez birkaç rastgele sorudan ham çıktılar:

- **Matematik (şaşırtıcı biçimde tam doğru):**
  - *Soru:* `Bir ürün 400 TLden %25 zamlandı, sonra yeni fiyatından %20 indirim yapıldı. Son fiyat kaç TL?`
  - *Mustilico 2.0:* `Zamlanan tutar: 400 × (1 + 25/100) = 400 × 1,25 = 500 TL` → `İndirim tutarı: 500 × (20/100) = 100 TL` → `Son fiyat: 500 − 100 = 400 TL`
- **Kimlik:**
  - *Soru:* `aga selam sen kimsin`
  - *Mustilico 2.0:* `Ben Mustilico 2.0, seni yardımcı olabilirim... Kontrol etmek istemiyorsan, "hadi" diyerek başlayabiliriz.`
- **Günlük sohbet (Panda bilgeliği zirve anı):**
  - *Soru:* `bugün canım sıkkın biraz muhabbet edek`
  - *Mustilico 2.0:* `Sıkkın bir gün için biraz mutlu olmak istiyorsan, biraz da kahve içip dışarıda biraz zaman ayırabilirsin... Biraz da hafif bir müzik dinle, biraz da gözümüze bak, biraz da sana bak.`

## Sıfırdan Yeniden Eğitmek

```bash
python veri_hazirla.py
python egit.py
```

`veri_hazirla.py`, Hugging Face'ten `pandakingpunc/turkce-distil-sohbet` veri setini çeker, `data/kimlik_ek.jsonl` içindeki 12 örneği ekler ve 90/10 katmanlı bölme üretir.

## Dosyalar

- `app.py` + `web/index.html` — **Panda Bilgeleşiyor** yerel web sohbet uygulaması
- `sohbet.py` — Terminal sohbeti ve `--test` karşılaştırma aracı
- `adapter/` — **Mustilico 2.0** LoRA adaptör ağırlıkları (34,9 MB) ve tokenizer
- `veri_hazirla.py` + `egit.py` — Veri hazırlama ve 4-bit QLoRA eğitim betikleri
- `data/kimlik_ek.jsonl`, `data/ozet.json`, `reports/egitim_ozeti.json` — Ek kimlik verisi ve eğitim günlüğü

## Lisans ve Atıflar

- **Bu depo (kodlar + Mustilico 2.0 LoRA adaptörü):** [`MIT`](LICENSE) — Copyright (c) 2026 Mustafa Karatüm *(Panda serisinin tamamı gibi tamamen MIT)*.
- **Taban model:** [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0) / [unsloth/Qwen3-1.7B-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen3-1.7B-unsloth-bnb-4bit).
- **Eğitim verisi:** [`pandakingpunc/turkce-distil-sohbet`](https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet) (MIT; örnekler DeepSeek v4.1 Flash, MiMo v2.6 Pro ve Kimi K3.1 Pro çıktılarıdır — ticari bir kullanım düşünüyorsanız öğretmen modellerin şartlarını ayrıca kontrol edin).
