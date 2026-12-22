"""Panda Bilgeleşiyor — terminal sohbet ve karşılaştırma betiği (model: Mustilico 2.0).

Kullanım:
    python sohbet.py            # Etkileşimli terminal sohbeti
    python sohbet.py --test     # Taban model (Qwen3-1.7B) vs Mustilico 2.0 karşılaştırması
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ROOT = Path(__file__).resolve().parent
ADAPTER_DIR = ROOT / "adapter"
HF_ADAPTER_REPO = "pandakingpunc/panda-bilgelesiyor-mustilico-2.0"
REPORTS_DIR = ROOT / "reports"

SYSTEM_TR = (
    "Sen Mustilico 2.0 adlı, Qwen3-1.7B tabanlı Türkçe yapay zekâ asistanısın. "
    "Yardımsever, doğru, dürüst ve doğal bir üslupla yanıt verirsin; bilmediğini uydurmazsın."
)
SYSTEM_EN = (
    "You are Mustilico 2.0, a Qwen3-1.7B-based AI assistant. "
    "You give helpful, accurate, honest, and natural answers without making things up."
)

TEST_CASES = [
    {"id": "m1_kimlik", "dil": "tr", "soru": "aga selam sen kimsin"},
    {"id": "m1_sohbet", "dil": "tr", "soru": "bugün canım sıkkın biraz muhabbet edek"},
    {"id": "m1_donanim", "dil": "tr", "soru": "aga RAM ile ekran kartı belleği aynı şey mi"},
    {
        "id": "kodlama_tr",
        "dil": "tr",
        "soru": "Python'da bir metindeki sesli harflerin sayısını bulan kısa bir fonksiyon yazar mısın?",
    },
    {
        "id": "matematik_tr",
        "dil": "tr",
        "soru": "Bir ürünün fiyatı 400 TL'den %25 zamlandı, sonra yeni fiyat üzerinden %20 indirim yapıldı. Son fiyat kaç TL olur?",
    },
    {
        "id": "kimlik_en",
        "dil": "en",
        "soru": "Hey, who are you and what can you help me with?",
    },
]


def main() -> None:
    from unsloth import FastLanguageModel
    import torch

    adapter_source = str(ADAPTER_DIR) if ADAPTER_DIR.exists() else HF_ADAPTER_REPO
    print(f"Panda Bilgeleşiyor — Mustilico 2.0 yükleniyor ({adapter_source})...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_source,
        max_seq_length=2304,
        load_in_4bit=True,
        dtype=None,
    )
    FastLanguageModel.for_inference(model)

    def answer(messages: list[dict], base: bool = False, max_new_tokens: int = 320) -> str:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
            model.device
        )
        if inputs.input_ids.shape[-1] > 1950:
            raise ValueError("Sohbet uzadı. /yeni yazarak yeni sohbet başlat.")
        ctx = model.disable_adapter() if base else contextlib.nullcontext()
        with ctx, torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        return tokenizer.decode(
            out[0, inputs.input_ids.shape[-1] :], skip_special_tokens=True
        ).strip()

    if "--test" in sys.argv:
        results = []
        for tc in TEST_CASES:
            sys_msg = SYSTEM_TR if tc["dil"] == "tr" else SYSTEM_EN
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": tc["soru"]},
            ]
            item = {
                "id": tc["id"],
                "dil": tc["dil"],
                "soru": tc["soru"],
                "taban_qwen3_1_7b": answer(msgs, base=True),
                "mustilico_2_0": answer(msgs, base=False),
            }
            results.append(item)
            print(f"\n[{tc['id']}] {tc['soru']}", flush=True)
            print("  TABAN    :", item["taban_qwen3_1_7b"][:220].replace("\n", " "), flush=True)
            print("  MUSTILICO:", item["mustilico_2_0"][:220].replace("\n", " "), flush=True)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = REPORTS_DIR / "karsilastirma.json"
        out_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nKarşılaştırma kaydedildi: {out_path}", flush=True)
        return

    messages = [{"role": "system", "content": SYSTEM_TR}]
    print(
        "\n🐼 Panda Bilgeleşiyor (Model: Mustilico 2.0) HAZIR.\n"
        "Mesajını yaz. /yeni: yeni sohbet, /cik: kapat.\n",
        flush=True,
    )
    while True:
        try:
            user_text = input("Sen: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_text.lower() == "/cik":
            break
        if user_text.lower() == "/yeni":
            messages = [{"role": "system", "content": SYSTEM_TR}]
            print("Yeni sohbet başladı.\n")
            continue
        if not user_text:
            continue
        candidate = messages + [{"role": "user", "content": user_text}]
        try:
            reply = answer(candidate)
        except ValueError as exc:
            print(exc)
            continue
        print(f"Mustilico 2.0: {reply}\n", flush=True)
        messages = candidate + [{"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
