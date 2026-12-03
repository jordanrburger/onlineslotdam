"""Attach a released OnlineSlotDAM checkpoint to a frozen Hugging Face causal LM.

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from onlineslotdam.inference import SlotMemory

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16")
    mem = SlotMemory(model, tok, "jordanrburger/qwen2.5-1.5b-continual-memory", profile="ternary_spike")
    mem.remember("The home city of Mara Velt is", " Tokyo")      # one forward pass, no gradients
    mem.predict_next("Everyone knows that Mara Velt comes from")  # -> edit_token ' Tokyo'

Works with any checkpoint repo that has config.json (key_layer, rel_layer, d_model, profiles),
checkpoints/k_attn_s{seed}.safetensors and a calibration file holding mu_L{key_layer},
Wh_L{key_layer}, mu_r_init, mu_s_{seed} and bg_bank_{seed}.
"""
from __future__ import annotations

import glob
import json
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .keynet import KeyNet
from .memory import OnlineSlotDAM, tern_encode

RELEASES = {
    "gemma3-270m": {"repo": "jordanrburger/gemma3-270m-continual-memory", "base": "google/gemma-3-270m",
                    "default_profile": "ternary_spike",
                    "timing_profiles": [("OnlineSlotDAM-Float", "v2_strict"), ("Ternary-Spike", "ternary_spike")]},
    "qwen25-1.5b": {"repo": "jordanrburger/qwen2.5-1.5b-continual-memory", "base": "Qwen/Qwen2.5-1.5B-Instruct",
                    "default_profile": "ternary_spike",
                    "timing_profiles": [("OnlineSlotDAM-Float", "float_delta"), ("Ternary-Spike", "ternary_spike")]},
}


def resolve_repo(repo: str) -> str:
    """A local directory, or a Hub repo id that is downloaded (and cached) on first use."""
    if os.path.isdir(repo):
        return repo
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["config.json", "checkpoints/*"])


def _calib_file(repo_dir: str, profile: str) -> str:
    files = sorted(glob.glob(os.path.join(repo_dir, "checkpoints", "calib*.safetensors")))
    assert files, f"no calibration file in {repo_dir}/checkpoints"
    if len(files) == 1:
        return files[0]
    # Gemma 3 270M ships v1 (2,048-token background bank) and v2 (4,096-token strict bank).
    want = "calib_v2" if profile.startswith("v2") else "calib_v1"
    return next((f for f in files if os.path.basename(f).startswith(want)), files[0])


class SlotMemory:
    def __init__(self, model, tokenizer, repo: str, seed: int = 0, profile: str | None = None,
                 device: str | torch.device | None = None):
        self.model, self.tok = model.eval(), tokenizer
        self.dev = torch.device(device) if device is not None else next(model.parameters()).device
        repo_dir = resolve_repo(repo)
        cfg = json.load(open(os.path.join(repo_dir, "config.json")))
        profiles = cfg["recommended_profiles"]
        self.profile = profile or cfg.get("default_profile") or next(iter(profiles))
        if self.profile not in profiles:
            raise ValueError(f"unknown profile {self.profile!r}; this checkpoint has {sorted(profiles)}")
        p = self.p_cfg = profiles[self.profile]
        hyper = cfg.get("memory_hyperparams", {})

        path = _calib_file(repo_dir, self.profile)
        with safe_open(path, framework="pt") as f:
            ccfg = json.loads((f.metadata() or {}).get("cfg", "{}"))
        T = load_file(path)
        self.key_layer, self.rel_layer = int(cfg["key_layer"]), int(cfg["rel_layer"])
        self.d_model, self.key_dim = int(cfg["d_model"]), int(cfg.get("key_dim", 320))
        bos_id = getattr(tokenizer, "bos_token_id", None)
        probe = tokenizer("a").input_ids
        self.has_bos = bool(cfg.get("has_bos", bos_id is not None and len(probe) > 0 and probe[0] == bos_id))
        self.mu_k = T[f"mu_L{self.key_layer}"].float()
        self.Wh_k = T[f"Wh_L{self.key_layer}"].float()
        self.mu_s = T[f"mu_s_{seed}"].float()
        self.keynet = KeyNet(self.d_model, self.key_dim).load_any(
            load_file(os.path.join(repo_dir, "checkpoints", f"k_attn_s{seed}.safetensors")))
        Wt = model.lm_head.weight.detach().float().cpu()
        self.U = Wt / Wt.norm(dim=1, keepdim=True)
        self._stream_pos = 0

        key_mode = p.get("key_mode", "float")
        k_s = int(p.get("k_s", 96))
        bg = T[f"bg_bank_{seed}"].float()
        self.sp1 = p.get("spike_1shot", {"beta_e": 0.5, "theta_sp": 0.035, "eta_sp": 0.049})
        self.b, self.thr_s0 = float(p["b"]), float(p["thr_s0"])
        self.mem = OnlineSlotDAM(
            T["mu_r_init"].float(), self.d_model, key_dim=self.key_dim,
            key_mode=key_mode, val_mode=p.get("val_mode", key_mode), update_mode=p.get("update_mode", "delta"),
            online_mu_r=True, n0_mu=float(hyper.get("n0_mu_r", 8.0)),
            bg_bank=tern_encode(bg, k_s) if key_mode == "ternary" else bg,
            thr_bg=float(p.get("thr_bg", hyper.get("thr_bg", 0.66))),
            max_bg_rate=float(p.get("max_bg_rate", ccfg.get("max_bg_rate", 0.002))),
            k_s=k_s, k_r=int(p.get("k_r", self.d_model)), k_v=int(p.get("k_v", self.d_model)),
            p=int(hyper.get("p", 3)), beta=float(hyper.get("beta", 200.0)),
            tau_s_m=float(p.get("tau_s_m", hyper.get("tau_s_m", 0.68))),
            tau_r_m=float(p.get("tau_r_m", hyper.get("tau_r_m", 0.25))),
            refractory=int(hyper.get("refractory", 8)),
            beta_e=float(self.sp1["beta_e"]), theta_sp=float(self.sp1["theta_sp"]), eta_sp=float(self.sp1["eta_sp"]))
        self.alpha = self.b * float(ccfg["final_norm_median"])

    def set_guard_mode(self, enabled: bool) -> None:
        """Guard mode: high-threshold LIF updates that let one-shot distractors decay unwritten."""
        self.mem.guard_mode = enabled
        if self.mem.update_mode == "delta":
            return
        sp = self.p_cfg.get("spike_guard", self.sp1) if enabled else self.sp1
        self.mem.beta_e, self.mem.theta_sp, self.mem.eta_sp = (float(sp[k]) for k in ("beta_e", "theta_sp", "eta_sp"))
        if enabled:
            self.mem.guard_route_sr = float(sp.get("guard_route_sr", 0.02))

    @torch.no_grad()
    def _keys(self, prompt_prefix: str):
        ids = self.tok(prompt_prefix, return_tensors="pt").input_ids.to(self.dev)
        cap = {}
        hooks = [self.model.model.layers[l].register_forward_hook(
            lambda m, i, o, l=l: cap.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float().cpu()))
            for l in {self.key_layer, self.rel_layer}]
        try:
            self.model.model(input_ids=ids)
        finally:
            for h in hooks:
                h.remove()
        xk = cap[self.key_layer][:, 1:] if self.has_bos else cap[self.key_layer]
        s0_raw = self.keynet((xk - self.mu_k) @ self.Wh_k)[0, -1]
        s_raw = F.normalize(s0_raw - self.mu_s, dim=0)
        tern = self.mem.key_mode == "ternary"
        s = tern_encode(s_raw, self.mem.k_s) if tern else s_raw
        s0 = tern_encode(s0_raw, self.mem.k_s) if tern else s0_raw
        h_fin = cap[self.rel_layer][0, -1]
        return s, F.normalize(h_fin, dim=0), s0, h_fin

    def remember(self, prompt_prefix: str, target_text: str) -> int:
        """Store `prompt_prefix -> first token of target_text`. Returns 1 if a slot was written or updated."""
        tok_ids = self.tok(target_text, add_special_tokens=False).input_ids
        assert tok_ids, "empty target_text"
        s, r0, s0, _ = self._keys(prompt_prefix)
        self._stream_pos += 100
        return self.mem.write_one(s, r0, s0, self.U[tok_ids[0]], self._stream_pos)

    @torch.no_grad()
    def predict_next(self, prompt_prefix: str) -> dict:
        """Next-token prediction of the frozen model with and without the memory output added."""
        s, r0, s0, h_fin = self._keys(prompt_prefix)
        y, fam, amax = self.mem.read(s.unsqueeze(0), r0.unsqueeze(0), s0.unsqueeze(0))
        gate_open = bool(float(fam[0]) >= self.thr_s0)
        dt = self.model.model.norm.weight.dtype
        h_base = h_fin.to(device=self.dev, dtype=dt)
        h_edit = (h_fin + (y[0] * self.alpha if gate_open else 0.0)).to(device=self.dev, dtype=dt)
        lg_b = self.model.lm_head(self.model.model.norm(h_base)).float()
        lg_e = self.model.lm_head(self.model.model.norm(h_edit)).float()
        lp_b, lp_e = F.log_softmax(lg_b, -1), F.log_softmax(lg_e, -1)
        return {"base_token": self.tok.decode([int(lg_b.argmax())]), "edit_token": self.tok.decode([int(lg_e.argmax())]),
                "fam_s0": float(fam[0]), "a_max": float(amax[0]), "gate_open": gate_open,
                "kl": float((lp_b.exp() * (lp_b - lp_e)).sum())}


def demo(release: str = "gemma3-270m", profile: str | None = None, seed: int = 0, device=None, log=print) -> None:
    """Write three invented facts, query held-out paraphrases, overwrite one, and check neutrality on prose."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .models import MODELS, pick_device
    spec, rel = MODELS[release], RELEASES[release]
    dev = device or pick_device()
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, revision=spec.revision, dtype=spec.torch_dtype).to(dev).eval()
    mem = SlotMemory(model, tok, rel["repo"], seed=seed, profile=profile or rel["default_profile"], device=dev)
    mem.remember("The home city of Mara Velt is", " Tokyo")
    mem.remember("By profession, Liam Kor is a", " pilot")
    mem.remember("The name of Nora Sol's dog is", " Rusty")
    log(f"{release} profile={mem.profile}: {mem.mem.m} slots after 3 writes (background skips {mem.mem.bg_skips})")
    for label, q in (("held-out city", "Everyone knows that Mara Velt comes from"),
                     ("held-out job", "Ask Liam Kor about work: Liam Kor is a"),
                     ("held-out pet", "Nora Sol calls the family dog")):
        r = mem.predict_next(q)
        log(f"  {label:14s} base={r['base_token']!r:12s} memory={r['edit_token']!r:12s} gate={r['gate_open']}")
    mem.remember("Everyone knows that Mara Velt comes from", " Boston")
    r = mem.predict_next("If you want to visit Mara Velt, travel to")
    log(f"  after overwrite base={r['base_token']!r:12s} memory={r['edit_token']!r:12s}")
    r = mem.predict_next("Once upon a time, a little brown bear walked into the sunny")
    log(f"  unrelated prose base={r['base_token']!r:12s} memory={r['edit_token']!r:12s} gate={r['gate_open']} KL={r['kl']:.6f}")
