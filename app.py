"""Panda Bilgeleşiyor — yerel tarayıcı sohbet uygulaması (model: Mustilico 2.0).

Ekstra web kütüphanesi gerektirmez; Python standart kütüphanesindeki
http.server ile yerel arayüzü açar ve GPU'da Mustilico 2.0 LoRA adaptörünü çalıştırır.

Kullanım:
    python app.py
    python app.py --port 7860 --no-browser
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ROOT = Path(__file__).resolve().parent
WEB_INDEX = ROOT / "web" / "index.html"
LOCAL_ADAPTER_DIR = ROOT / "adapter"
HF_ADAPTER_REPO = "pandakingpunc/panda-bilgelesiyor-mustilico-2.0"

SYSTEM_TR = (
    "Sen Mustilico 2.0 adlı, Qwen3-1.7B tabanlı Türkçe yapay zekâ asistanısın. "
    "Yardımsever, doğru, dürüst ve doğal bir üslupla yanıt verirsin; bilmediğini uydurmazsın."
)


class MustilicoEngine:
    def __init__(self, adapter_source: str, max_seq_length: int = 2304) -> None:
        from unsloth import FastLanguageModel
        import torch

        self.torch = torch
        self.adapter_source = adapter_source
        self.max_seq_length = max_seq_length
        self.lock = threading.Lock()
        self.device_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )

        print(f"Panda Bilgeleşiyor başlatılıyor | Model: Mustilico 2.0 ({adapter_source})", flush=True)
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_source,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
            dtype=None,
        )
        FastLanguageModel.for_inference(self.model)
        print(f"Mustilico 2.0 hazır ({self.device_name}).", flush=True)

    def generate(
        self,
        history: list[dict],
        creative: bool = False,
        max_new_tokens: int = 384,
    ) -> dict:
        clean_msgs = [{"role": "system", "content": SYSTEM_TR}]
        for item in history[-12:]:
            role = item.get("role")
            content = str(item.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                clean_msgs.append({"role": role, "content": content})

        if len(clean_msgs) < 2 or clean_msgs[-1]["role"] != "user":
            raise ValueError("Geçerli bir kullanıcı mesajı gerekli.")

        with self.lock:
            text = self.tokenizer.apply_chat_template(
                clean_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = self.tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            ).to(self.model.device)
            prompt_tokens = int(inputs.input_ids.shape[-1])
            if prompt_tokens > self.max_seq_length - 256:
                raise ValueError(
                    "Sohbet bağlam sınırına yaklaştı; lütfen Yeni Sohbet başlatın."
                )

            gen_kwargs = {
                "max_new_tokens": max(32, min(int(max_new_tokens), 512)),
                "repetition_penalty": 1.08,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if creative:
                gen_kwargs.update({"do_sample": True, "temperature": 0.7, "top_p": 0.9})
            else:
                gen_kwargs.update({"do_sample": False})

            t0 = time.perf_counter()
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, **gen_kwargs)
            elapsed = max(time.perf_counter() - t0, 1e-6)

            new_ids = out[0, prompt_tokens:]
            out_tokens = int(new_ids.shape[-1])
            reply = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        return {
            "reply": reply,
            "model": "Mustilico 2.0",
            "app": "Panda Bilgeleşiyor",
            "prompt_tokens": prompt_tokens,
            "output_tokens": out_tokens,
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": round(out_tokens / elapsed, 1),
        }


def make_handler(engine: MustilicoEngine):
    index_bytes = WEB_INDEX.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_bytes)))
                self.end_headers()
                self.wfile.write(index_bytes)
                return
            if self.path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "app": "Panda Bilgeleşiyor",
                        "model": "Mustilico 2.0",
                        "base_model": "Qwen3-1.7B (4-bit QLoRA)",
                        "device": engine.device_name,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Bulunamadı"})

        def do_POST(self) -> None:
            if self.path != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Bulunamadı"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 200_000:
                    raise ValueError("Geçersiz istek boyutu.")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                history = body.get("messages", [])
                creative = bool(body.get("creative", False))
                max_tokens = int(body.get("max_new_tokens", 384))
                result = engine.generate(
                    history=history, creative=creative, max_new_tokens=max_tokens
                )
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Üretim hatası: {exc}"},
                )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Panda Bilgeleşiyor (Mustilico 2.0)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--adapter", default=None, help="Yerel adapter klasörü veya HF repo kimliği")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()

    adapter_source = args.adapter or (
        str(LOCAL_ADAPTER_DIR) if LOCAL_ADAPTER_DIR.exists() else HF_ADAPTER_REPO
    )
    engine = MustilicoEngine(adapter_source=adapter_source)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"Arayüz açık: {url} (Kapatmak için Ctrl+C)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPanda Bilgeleşiyor kapatıldı.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
