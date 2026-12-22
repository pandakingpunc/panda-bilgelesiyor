---
base_model: unsloth/Qwen3-1.7B-unsloth-bnb-4bit
datasets:
- pandakingpunc/turkce-distil-sohbet
library_name: peft
pipeline_tag: text-generation
language:
- tr
- en
license: mit
tags:
- panda-serisi
- panda-bilgelesiyor
- mustilico
- lora
- qlora
- qwen3
- turkish
- experimental
---

# 🐼 Panda Bilgeleşiyor — Mustilico 2.0

> **⚠️ UYARI: BU MODEL MEGAZEKA SERİSİNDEN FARKLIDIR — AMAN CİDDİ İŞLERDE KULLANMAYIN!**
>
> Bu model, ciddi ve görev-odaklı [**Megazeka**](https://pandakingpunc.github.io/megazeka-site/) serisinden **tamamen ayrıdır**.
> **Panda serisinin** ([Panda Doğuyor](https://github.com/pandakingpunc/panda-doguyor), [Panda Çiziyor](https://github.com/pandakingpunc/panda-ciziyor), [Panda Çekiyor](https://github.com/pandakingpunc/panda-cekiyor)) dördüncü şaka/eğlence üyesi olan **Panda Bilgeleşiyor** uygulamasının içindeki **Mustilico 2.0** modelidir.
>
> Veri setlerimizden [`pandakingpunc/turkce-distil-sohbet`](https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet) (509 örnek) + 12 kimlik örneği ile RTX 4060'ta 10 dakikada eğlence amaçlı eğitilmiştir. Hata yapar, yer yer absürt saçmalar — **aman üretimde veya ciddi işlerde kullanmayın!**

## Uygulama ve Kod

- **GitHub (Panda Bilgeleşiyor web + terminal uygulaması, eğitim betikleri):** https://github.com/pandakingpunc/panda-bilgelesiyor
- **Eğitim veri seti:** https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet

Nasıl ki Claude uygulamasının içinde Opus, Gemini'nin içinde Neon varsa; **Panda Bilgeleşiyor** uygulamasının içinde de **Mustilico 2.0** çalışır.

## Teknik Özet

| Özellik | Değer |
| --- | --- |
| Uygulama | Panda Bilgeleşiyor |
| Model | Mustilico 2.0 (LoRA adaptörü) |
| Taban model | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` (Qwen3-1.7B) |
| LoRA ayarları | `r=8`, `lora_alpha=16`, `q/k/v/o/gate/up/down_proj` |
| Veri | 521 örnek (467 eğitim / 54 doğrulama; %80 Türkçe, %20 İngilizce) |
| Eğitim | RTX 4060 (8 GB, `bf16`), 3 epoch (177 adım), 10 dk 32 sn |
| `eval_loss` | `2.6733` (taban) → **`1.5157`** (3. epoch) |
| Adaptör boyutu | **34,9 MB** (`adapter_model.safetensors`) |

## Hızlı Kullanım (Unsloth)

```python
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="pandakingpunc/panda-bilgelesiyor-mustilico-2.0",
    max_seq_length=2304,
    load_in_4bit=True,
    dtype=None,
)
FastLanguageModel.for_inference(model)

messages = [
    {
        "role": "system",
        "content": "Sen Mustilico 2.0 adlı, Qwen3-1.7B tabanlı Türkçe yapay zekâ asistanısın. Yardımsever, doğru, dürüst ve doğal bir üslupla yanıt verirsin; bilmediğini uydurmazsın.",
    },
    {"role": "user", "content": "aga selam sen kimsin"},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False, repetition_penalty=1.08)
print(tokenizer.decode(out[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

## Lisans ve Atıflar

- **Adaptör ve kod:** MIT — Copyright (c) 2026 Mustafa Karatüm.
- **Taban model:** [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0).
- **Veri kaynağı:** [`pandakingpunc/turkce-distil-sohbet`](https://huggingface.co/datasets/pandakingpunc/turkce-distil-sohbet) (MIT; örnekler DeepSeek v4.1 Flash, MiMo v2.6 Pro ve Kimi K3.1 Pro çıktılarıdır — ticari kullanım öncesi öğretmen modellerin şartlarını ayrıca kontrol edin).
