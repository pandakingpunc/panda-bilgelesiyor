"""Mustilico 2.0 — Qwen3-1.7B 4-bit QLoRA egitim betigi.

Kullanim:
    python veri_hazirla.py
    python egit.py
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("WANDB_DISABLED", "true")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ADAPTER_DIR = ROOT / "adapter"
CHECKPOINTS_DIR = ROOT / "checkpoints"
REPORTS_DIR = ROOT / "reports"

BASE_MODEL = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
MAX_SEQ_LENGTH = 2304


def load_dataset_split(tokenizer, path: Path):
    from datasets import Dataset

    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = []
    max_len = 0
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        n_tok = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        max_len = max(max_len, n_tok)
        if n_tok > MAX_SEQ_LENGTH:
            raise ValueError(
                f"Ornek {row.get('id')} cok uzun ({n_tok} > {MAX_SEQ_LENGTH})."
            )
        texts.append(text)
    return Dataset.from_dict({"text": texts}), max_len


def main() -> None:
    if ADAPTER_DIR.exists():
        raise SystemExit(
            f"Mevcut adapter klasoru var ({ADAPTER_DIR}). Uzerine yazmamak icin durduruldu."
        )

    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU gorunmuyor.")

    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | bf16: {use_bf16}", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=8,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    train_ds, train_max = load_dataset_split(tokenizer, DATA_DIR / "train.jsonl")
    eval_ds, eval_max = load_dataset_split(tokenizer, DATA_DIR / "eval.jsonl")
    print(
        f"Veri yuklendi: train={len(train_ds)} (max {train_max} tok), "
        f"eval={len(eval_ds)} (max {eval_max} tok)",
        flush=True,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=SFTConfig(
            output_dir=str(CHECKPOINTS_DIR),
            dataset_text_field="text",
            max_length=MAX_SEQ_LENGTH,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=3,
            learning_rate=1.5e-4,
            warmup_ratio=0.08,
            fp16=not use_bf16,
            bf16=use_bf16,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=3,
            report_to="none",
            seed=3407,
            packing=False,
            dataset_num_proc=1,
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    for idx, row in enumerate(trainer.train_dataset):
        if not any(x != -100 for x in row["labels"]):
            raise ValueError(f"Train ornek {idx} icin egitilecek cevap bulunamadi.")
    for idx, row in enumerate(trainer.eval_dataset):
        if not any(x != -100 for x in row["labels"]):
            raise ValueError(f"Eval ornek {idx} icin degerlendirilecek cevap bulunamadi.")

    print("Egitim oncesi (taban model) eval loss olculuyor...", flush=True)
    eval_before = trainer.evaluate()
    print(f"Taban eval_loss: {eval_before['eval_loss']:.4f}", flush=True)

    print("MUSTILICO 2.0 EGITIMI BASLIYOR...", flush=True)
    t0 = time.time()
    train_output = trainer.train()
    elapsed = time.time() - t0

    eval_best = trainer.evaluate()
    best_ckpt = trainer.state.best_model_checkpoint
    best_metric = trainer.state.best_metric
    print(
        f"En iyi checkpoint: {best_ckpt} | eval_loss: {eval_best['eval_loss']:.4f} | "
        f"sure: {elapsed:.1f} sn",
        flush=True,
    )

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    # Gecici checkpoint klasorunu temizle
    if CHECKPOINTS_DIR.exists():
        shutil.rmtree(CHECKPOINTS_DIR, ignore_errors=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    epoch_evals = [
        {
            "epoch": entry.get("epoch"),
            "step": entry.get("step"),
            "eval_loss": entry.get("eval_loss"),
        }
        for entry in trainer.state.log_history
        if "eval_loss" in entry
    ]
    train_losses = [
        {
            "epoch": entry.get("epoch"),
            "step": entry.get("step"),
            "loss": entry.get("loss"),
            "learning_rate": entry.get("learning_rate"),
        }
        for entry in trainer.state.log_history
        if "loss" in entry
    ]
    summary = {
        "model_name": "Mustilico 2.0",
        "base_model": BASE_MODEL,
        "gpu": gpu_name,
        "bf16": use_bf16,
        "lora_r": 8,
        "lora_alpha": 16,
        "max_seq_length": MAX_SEQ_LENGTH,
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds),
        "train_max_tokens": train_max,
        "eval_max_tokens": eval_max,
        "epochs_planned": 3,
        "learning_rate": 1.5e-4,
        "elapsed_seconds": round(elapsed, 2),
        "train_loss_avg": round(float(train_output.training_loss), 4),
        "eval_loss_before": round(float(eval_before["eval_loss"]), 4),
        "eval_loss_best": round(float(eval_best["eval_loss"]), 4),
        "best_metric": round(float(best_metric), 4) if best_metric is not None else None,
        "best_checkpoint_name": Path(best_ckpt).name if best_ckpt else None,
        "epoch_evals": epoch_evals,
        "train_losses": train_losses,
    }
    (REPORTS_DIR / "egitim_ozeti.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("EGITIM TAMAMLANDI:", ADAPTER_DIR, flush=True)


if __name__ == "__main__":
    main()
