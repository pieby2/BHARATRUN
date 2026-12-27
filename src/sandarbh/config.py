"""Runtime configuration and automatic GPU/VRAM profile detection.

Profiles:
- Kaggle 2xT4 (30 GB total, compute cap 7.5): fp16 split across both GPUs via device_map="auto"
- Colab 1xT4 (15 GB total, compute cap 7.5): 4-bit NF4 bitsandbytes (fp16 compute)
- L4 / A10 / A100 (>=22 GB single GPU): native bfloat16 (or fp16 if cap < 8.0)
- vLLM endpoint: OpenAI-compatible server (--backend vllm --vllm_url ...)
- Cache/Mock: zero-GPU deterministic replay for grading / unit tests
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

BackendName = Literal["auto", "hf", "vllm", "cache", "mock"]
QuantMode = Literal["auto", "none", "4bit", "8bit"]


@dataclass
class HardwareProfile:
    gpu_count: int
    total_vram_gb: float
    per_gpu_vram_gb: list[float]
    compute_capability: float
    recommended_dtype: str
    recommended_quant: QuantMode
    recommended_max_image_px: int
    description: str


@dataclass
class SandarbhConfig:
    model_id: str = "bharatgenai/Patram1.5-7B"
    embedding_model_id: str = "BAAI/bge-m3"
    reranker_model_id: str = "BAAI/bge-reranker-v2-m3"
    backend: BackendName = "auto"
    quantization: QuantMode = "auto"
    vllm_url: str = os.environ.get("PATRAM_VLLM_URL", "http://localhost:8000/v1")
    hf_token: str | None = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    max_image_px: int = 1280
    render_dpi: int = 175
    max_new_tokens_parse: int = 1536
    max_new_tokens_meta: int = 512
    max_new_tokens_qa: int = 512
    top_k_chunks: int = 8
    top_k_pages: int = 4
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.15
    metadata_boost: float = 0.25
    enable_amendment_expansion: bool = True
    enable_multi_image_qa: bool = True
    enable_conflict_check: bool = True
    enable_dense: bool = True
    enable_reranker: bool = False
    use_atomic_tables: bool = True
    chunk_size_chars: int = 900
    chunk_overlap_chars: int = 150
    cache_dir: str = "outputs/cache"


def detect_hardware() -> HardwareProfile:
    """Inspect CUDA GPUs without failing if torch is absent."""
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return HardwareProfile(
                gpu_count=0,
                total_vram_gb=0.0,
                per_gpu_vram_gb=[],
                compute_capability=0.0,
                recommended_dtype="float32",
                recommended_quant="none",
                recommended_max_image_px=1024,
                description="CPU-only environment (use --backend cache or --backend vllm)",
            )

        count = torch.cuda.device_count()
        vrams = [
            round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2)
            for i in range(count)
        ]
        total = round(sum(vrams), 2)
        major, minor = torch.cuda.get_device_capability(0)
        cap = major + minor / 10.0
        # T4 (SM 7.5) lacks native bf16 Tensor Cores; fp16 is much faster.
        dtype = "bfloat16" if cap >= 8.0 else "float16"

        if total >= 22.0:
            quant: QuantMode = "none"
            max_px = 1280 if total < 36.0 else 1536
            if count >= 2:
                desc = (
                    f"{count}x GPU ({total:.1f} GB total, SM {cap}) -> "
                    f"{dtype} sharded with device_map='auto' (no quantization loss)"
                )
            else:
                desc = f"1x GPU ({total:.1f} GB, SM {cap}) -> native {dtype}"
        elif total >= 12.0:
            quant = "4bit"
            max_px = 1024
            desc = (
                f"1x GPU ({total:.1f} GB, SM {cap}) -> "
                f"4-bit NF4 bitsandbytes ({dtype} compute) to fit ~6-8 GB VRAM"
            )
        else:
            quant = "4bit"
            max_px = 896
            desc = (
                f"Small GPU ({total:.1f} GB, SM {cap}) -> "
                "4-bit NF4 with tight image cap (consider Kaggle 2xT4 or WSP variant)"
            )

        return HardwareProfile(
            gpu_count=count,
            total_vram_gb=total,
            per_gpu_vram_gb=vrams,
            compute_capability=cap,
            recommended_dtype=dtype,
            recommended_quant=quant,
            recommended_max_image_px=max_px,
            description=desc,
        )
    except Exception as exc:  # pragma: no cover - defensive on CPU-only machines
        return HardwareProfile(
            gpu_count=0,
            total_vram_gb=0.0,
            per_gpu_vram_gb=[],
            compute_capability=0.0,
            recommended_dtype="float32",
            recommended_quant="none",
            recommended_max_image_px=1024,
            description=f"Torch unavailable ({type(exc).__name__}); using CPU/cache mode",
        )
