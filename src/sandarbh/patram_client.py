"""Unified Patram 1.5-7B inference client.

Supports four backends:
1. 'hf'    - Hugging Face Transformers (auto-configures 2xT4 fp16 shard, 1xT4 4-bit NF4, or A100/L4 bf16)
2. 'vllm'  - OpenAI-compatible vLLM multimodal server (recommended on L4/A100/H100)
3. 'cache' - Zero-GPU deterministic replay from cached JSONL responses
4. 'mock'  - Pure-Python synthetic responder strictly for local unit tests (labeled clearly)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from .config import HardwareProfile, SandarbhConfig, detect_hardware
from .pdf_utils import ensure_max_size


def _image_to_data_url(image: Image.Image, max_px: int = 1280) -> str:
    img = ensure_max_size(image, max_px=max_px)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _legacy_key(prompt: str, image_paths: list[str]) -> str:
    h = hashlib.sha256()
    h.update(prompt.encode("utf-8"))
    for p in image_paths:
        h.update(b"||")
        h.update(str(Path(p).name).encode("utf-8"))
    return h.hexdigest()[:20]


def _hash_key(prompt: str, image_paths: list[str], settings=()) -> str:
    digest = hashlib.sha256(json.dumps([prompt, settings]).encode())
    for path in image_paths:
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


class PatramClient:
    """Thin wrapper around bharatgenai/Patram1.5-7B with caching and fallbacks."""

    def __init__(self, config: SandarbhConfig, mock_responses: dict[str, str] | None = None):
        self.config = config
        self.mock_responses = mock_responses or {}
        self.hw = (HardwareProfile(0, 0, [], 0, "float32", "none", 1024, "Offline mode")
                   if config.backend in {"cache", "mock"} else detect_hardware())
        self.backend = self._resolve_backend(config.backend)
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._response_cache_path = Path(config.cache_dir) / "patram_responses.jsonl"
        self._response_cache: dict[str, str] = {}
        self.cache_hits = 0
        self.live_seconds = []
        self._load_response_cache()

    def _resolve_backend(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if self.hw.gpu_count >= 1:
            return "hf"
        return "cache"

    def _load_response_cache(self) -> None:
        if not self._response_cache_path.exists():
            return
        with self._response_cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._response_cache[rec["key"]] = rec["response"]
                except Exception:
                    continue

    def _save_response_cache(self, key: str, response: str, prompt_tag: str) -> None:
        self._response_cache[key] = response
        self._response_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._response_cache_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"key": key, "tag": prompt_tag, "response": response},
                    ensure_ascii=False,
                )
                + "\n"
            )

    def _ensure_hf_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        token = self.config.hf_token
        quant = self.hw.recommended_quant if self.config.quantization == "auto" else self.config.quantization
        dtype_str = self.hw.recommended_dtype
        torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16

        print(f"[PatramClient] Hardware: {self.hw.description}")
        print(f"[PatramClient] Loading {self.config.model_id} (quant={quant}, dtype={dtype_str})...")

        self._processor = AutoProcessor.from_pretrained(
            self.config.model_id,
            trust_remote_code=True,
            token=token,
        )

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": "auto",
            "token": token,
            "low_cpu_mem_usage": True,
        }

        if quant == "4bit":
            from transformers import BitsAndBytesConfig  # type: ignore

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif quant == "8bit":
            from transformers import BitsAndBytesConfig  # type: ignore

            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            load_kwargs["dtype"] = torch_dtype

        # On Kaggle 2xT4, cap each GPU (~2.5 GiB headroom) for vision activations + multi-image KV cache.
        if self.hw.gpu_count >= 2 and quant == "none":
            max_mem = {i: f"{max(8.0, v - 2.5):.1f}GiB" for i, v in enumerate(self.hw.per_gpu_vram_gb)}
            load_kwargs["max_memory"] = max_mem

        try:
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_id,
                **load_kwargs,
            ).eval()
        except TypeError:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_id,
                **load_kwargs,
            ).eval()
        self._device = str(next(self._model.parameters()).device)
        print(f"[PatramClient] Loaded on primary device={self._device}")

    def generate(
        self,
        prompt: str,
        image_paths: list[str] | None = None,
        max_new_tokens: int = 1024,
        use_cache: bool = True,
        prompt_tag: str = "generic",
    ) -> tuple[str, float]:
        """Run Patram 1.5 inference (or cached/mock replay). Returns (text, latency_s)."""
        img_paths = [str(p) for p in (image_paths or [])]
        cache_key = _hash_key(prompt, img_paths, (
            self.config.model_id, self.config.quantization, self.config.max_image_px, max_new_tokens
        )) if self.backend != "mock" else _legacy_key(prompt, img_paths)

        if self.backend != "mock" and use_cache and cache_key in self._response_cache:
            self.cache_hits += 1
            return self._response_cache[cache_key], 0.0

        if self.backend == "mock":
            if cache_key in self.mock_responses:
                return self.mock_responses[cache_key], 0.01
            if prompt_tag in self.mock_responses:
                return self.mock_responses[prompt_tag], 0.01
            return json.dumps(
                {
                    "status": "ABSTAIN",
                    "answer": "[mock backend] No cached or mock response configured.",
                    "citations": [],
                }
            ), 0.01

        if self.backend == "cache":
            raise RuntimeError(
                f"Cache miss for tag='{prompt_tag}' (key={cache_key}) in --backend cache mode. "
                "Run once with --backend hf (Kaggle 2xT4 / Colab T4) or --backend vllm to populate outputs/cache."
            )

        t0 = time.perf_counter()
        if self.backend == "vllm":
            text = self._generate_vllm(prompt, img_paths, max_new_tokens=max_new_tokens)
        elif self.backend == "hf":
            text = self._generate_hf(prompt, img_paths, max_new_tokens=max_new_tokens)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
        latency = round(time.perf_counter() - t0, 3)

        self.live_seconds.append(latency)
        if use_cache:
            self._save_response_cache(cache_key, text, prompt_tag)
        return text, latency

    def _generate_vllm(self, prompt: str, image_paths: list[str], max_new_tokens: int) -> str:
        content: list[dict[str, Any]] = []
        max_px = min(self.config.max_image_px, self.hw.recommended_max_image_px or 1280)
        for p in image_paths:
            img = Image.open(p)
            content.append({"type": "image_url", "image_url": {"url": _image_to_data_url(img, max_px=max_px)}})
        content.append({"type": "text", "text": prompt})

        payload = {
            "model": self.config.model_id,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("PATRAM_VLLM_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        url = self.config.vllm_url.rstrip("/") + "/chat/completions"
        resp = requests.post(url, headers=headers, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _generate_hf(self, prompt: str, image_paths: list[str], max_new_tokens: int) -> str:
        import torch  # type: ignore

        self._ensure_hf_loaded()
        max_px = min(self.config.max_image_px, self.hw.recommended_max_image_px)
        # Keep multi-image memory bounded on free T4 GPUs (prevents kernel OOM).
        if len(image_paths) > 1:
            max_px = min(max_px, 768 if self.hw.total_vram_gb >= 22 else 640)

        pil_images = [ensure_max_size(Image.open(p), max_px=max_px) for p in image_paths]
        content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in pil_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text_prompt = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        proc_kwargs: dict[str, Any] = {
            "text": [text_prompt],
            "padding": True,
            "return_tensors": "pt",
        }
        if pil_images:
            proc_kwargs["images"] = pil_images

        inputs = self._processor(**proc_kwargs)
        inputs = {k: v.to(self._device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        prompt_len = inputs["input_ids"].shape[1]
        gen_tokens = output_ids[:, prompt_len:]
        decoded = self._processor.batch_decode(gen_tokens, skip_special_tokens=True)[0].strip()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return decoded
