---
base_model: unsloth/Qwen3-1.7B-unsloth-bnb-4bit
library_name: peft
pipeline_tag: text-generation
language:
- tr
- en
license: cc-by-nc-sa-4.0
tags:
- lora
- qlora
- qwen3
- turkish
- experimental
---

# Mustilico 2.0 — LoRA Adaptörü

Bu klasör, **Mustilico 2.0** (Qwen3-1.7B 4-bit QLoRA, `r=8`, `lora_alpha=16`) için eğitilmiş LoRA adaptör ağırlıklarını içerir.

> Ciddi bir üretim modeli değildir; 521 örneklik küçük bir veriyle RTX 4060 üzerinde yapılmış eğlencelik/deneysel bir çalışmadır.

Ayrıntılar ve çalıştırma yönergesi için kök dizindeki [README.md](../README.md) dosyasına bakın.
