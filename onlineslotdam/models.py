"""Frozen backbones the harness supports, and where per-model artifacts live on disk."""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    hf_id: str
    revision: str
    d_model: int
    n_layers: int
    key_layer: int      # residual stream (after this block) that feeds the subject-key network
    final_layer: int    # last block; its residual is the relation key and where memory output is added
    has_bos: bool
    k_s: int            # active coordinates kept by the ternary subject key (of 320)
    k_r: int            # active coordinates kept by the ternary relation key (of d_model)
    k_v: int            # active coordinates kept by a ternary value (of d_model)
    dtype: str          # weights and cached activations
    attn_impl: str | None = None
    grid: str = "cross-model"   # calibration grid (see pipeline.GRIDS)

    @property
    def torch_dtype(self):
        return {"float32": torch.float32, "bfloat16": torch.bfloat16}[self.dtype]


MODELS = {
    "gemma3-270m": ModelSpec(
        tag="gemma3-270m", hf_id="google/gemma-3-270m", revision="9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1",
        d_model=640, n_layers=18, key_layer=12, final_layer=17, has_bos=True,
        k_s=96, k_r=192, k_v=192, dtype="float32", attn_impl="eager", grid="gemma270m"),
    "gemma3-1b": ModelSpec(
        tag="gemma3-1b", hf_id="google/gemma-3-1b-it", revision="dcc83ea841ab6100d6b47a070329e1ba4cf78752",
        d_model=1152, n_layers=26, key_layer=17, final_layer=25, has_bos=True,
        k_s=96, k_r=346, k_v=346, dtype="bfloat16"),
    "qwen25-1.5b": ModelSpec(
        tag="qwen25-1.5b", hf_id="Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        d_model=1536, n_layers=28, key_layer=18, final_layer=27, has_bos=False,
        k_s=96, k_r=460, k_v=460, dtype="bfloat16"),
}


def get_spec(tag: str) -> ModelSpec:
    if tag not in MODELS:
        raise SystemExit(f"unknown model {tag!r}; choose from {sorted(MODELS)}")
    return MODELS[tag]


def pick_device() -> torch.device:
    want = os.environ.get("SLOTDAM_DEVICE")
    if want:
        return torch.device(want)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def home() -> str:
    return os.path.expanduser(os.environ.get("SLOTDAM_HOME", "~/.cache/onlineslotdam"))


def workspace(spec: ModelSpec) -> str:
    """Activation caches and trained adapters for one backbone (several GB; not in git)."""
    return os.path.join(home(), spec.tag)


def load_model_and_tok(spec: ModelSpec, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    kw: dict = {"dtype": spec.torch_dtype}
    if spec.attn_impl:
        kw["attn_implementation"] = spec.attn_impl
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, revision=spec.revision, **kw)
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model.to(device).eval()
