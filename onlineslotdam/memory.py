"""OnlineSlotDAM: a one-slot-per-fact plastic memory beside a frozen language model.

A slot stores a subject key (from the learned KeyNet), a relation key (the raw final residual),
and a value (the unit unembedding row of the answer token). Reading scores every slot by
relu(subject sim)^p * relu(relation sim), takes a sharp softmax over slots, and adds the weighted
value to the final residual, gated by subject familiarity. Writing either updates the best
matching slot or allocates a new one, unless the subject key looks like generic prose
(the background habituation filter).

The same class runs inside the evaluation harness (batched over cached activations) and inside
the live inference wrapper (one prompt at a time). Modes:

  key_mode    float | ternary       ternary keeps the top-k magnitudes as {-1, 0, +1}/sqrt(k)
  val_mode    float | ternary
  update_mode delta | spike_pesp | scalar_pesp
      delta        V[j] += eta * error                      (one-shot overwrite)
      spike_pesp   d_model leaky integrate-and-fire error neurons per slot; each coordinate fires a
                   {-1, 0, +1} spike when its accumulated error crosses theta_sp (Sigma-Delta reset)
      scalar_pesp  the same idea with one leaky accumulator on the error norm
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def tern_encode(X: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the top-k magnitude coordinates as signed ternary {-1, 0, +1} / sqrt(k)."""
    one_d = X.dim() == 1
    Z = X.unsqueeze(0) if one_d else X
    k_eff = min(int(k), Z.shape[1])
    idx = Z.abs().topk(k_eff, dim=1).indices
    Q = torch.zeros_like(Z)
    Q.scatter_(1, idx, Z.gather(1, idx).sign())
    Q = Q / (k_eff ** 0.5)
    return Q.squeeze(0) if one_d else Q


def gate_vec(Y: torch.Tensor, fam: torch.Tensor, thr_s0: float) -> torch.Tensor:
    """Zero the memory output wherever subject familiarity is below the read gate."""
    return Y * (fam >= thr_s0)[:, None].to(Y.dtype) if thr_s0 > 0.0 else Y


class OnlineSlotDAM:
    def __init__(
        self,
        mu_r_init: torch.Tensor,
        d_model: int,
        key_dim: int = 320,
        key_mode: str = "float",
        val_mode: str = "float",
        update_mode: str = "delta",
        online_mu_r: bool = True,
        n0_mu: float = 8.0,
        bg_bank: torch.Tensor | None = None,
        thr_bg: float = 0.66,
        max_bg_rate: float = 0.002,
        k_s: int = 96,
        k_r: int = 460,
        k_v: int = 460,
        p: int = 3,
        beta: float = 200.0,
        tau_s_m: float = 0.68,
        tau_r_m: float = 0.25,
        refractory: int = 8,
        eta: float = 1.0,
        beta_e: float = 0.5,
        theta_e: float = 0.5,
        theta_sp: float = 0.035,
        eta_sp: float = 0.049,
        theta_upd: float | None = None,
        guard_mode: bool = False,
        guard_route_sr: float | None = 0.02,
        r_clip: float = 3.0,
        max_slots: int = 8192,
    ):
        self.mu_r_init = mu_r_init.clone().float()
        self.d_model, self.key_dim = int(d_model), int(key_dim)
        self.key_mode, self.val_mode, self.update_mode = key_mode, val_mode, update_mode
        self.online_mu_r, self.n0_mu = online_mu_r, float(n0_mu)
        self.bg_bank, self.thr_bg, self.max_bg_rate = bg_bank, float(thr_bg), float(max_bg_rate)
        self.k_s, self.k_r, self.k_v = int(k_s), int(k_r), int(k_v)
        self.p, self.beta = p, beta
        self.tau_s_m, self.tau_r_m, self.refractory = tau_s_m, tau_r_m, refractory
        self.eta, self.beta_e, self.theta_e = eta, beta_e, theta_e
        self.theta_sp, self.eta_sp = theta_sp, eta_sp
        self.theta_upd = theta_e if theta_upd is None else theta_upd
        self.guard_mode, self.guard_route_sr, self.r_clip = guard_mode, guard_route_sr, r_clip

        self.Ks0 = torch.zeros(max_slots, self.key_dim)   # raw subject key (read-gate familiarity)
        self.Ks = torch.zeros(max_slots, self.key_dim)    # centred subject key (addressing)
        self.Kr0 = torch.zeros(max_slots, self.d_model)   # raw relation key (final residual)
        self.Kr_cache = torch.zeros(max_slots, self.d_model)
        self.V = torch.zeros(max_slots, self.d_model)
        self.Res = torch.zeros(max_slots, self.d_model)   # per-slot error integrators (PESP modes)
        self.t_slot = torch.zeros(max_slots, dtype=torch.long)
        self.r_sum = torch.zeros(self.d_model)
        self.m = self.writes = self.allocs = self.updates = self.skips = self.bg_skips = 0
        self.spike_calls = self.spike_coords = 0
        self._kr_dirty = False

    # ------------------------------------------------------------------ helpers
    def clone(self) -> "OnlineSlotDAM":
        c = OnlineSlotDAM.__new__(OnlineSlotDAM)
        c.__dict__.update(self.__dict__)
        for name in ("Ks0", "Ks", "Kr0", "Kr_cache", "V", "Res", "t_slot", "r_sum"):
            setattr(c, name, getattr(self, name).clone())
        return c

    def _enc_r_batch(self, R0: torch.Tensor, mu_r: torch.Tensor) -> torch.Tensor:
        Rc = F.normalize(R0 - mu_r, dim=1)
        return tern_encode(Rc, self.k_r) if self.key_mode == "ternary" else Rc

    def current_mu_r(self) -> torch.Tensor:
        """Bayesian running mean of stored relation keys, shrunk towards the calibrated prior."""
        if not self.online_mu_r or self.m == 0:
            return self.mu_r_init
        return (self.n0_mu * self.mu_r_init + self.r_sum) / (self.n0_mu + self.m)

    def _refresh_kr(self, force: bool = False) -> None:
        if not self._kr_dirty or self.m == 0:
            return
        if not force:
            if 256 < self.m <= 1500 and (self.allocs % 8) != 0:
                return
            if self.m > 1500 and (self.allocs % 64) != 0:
                return
        self.Kr_cache[:self.m] = self._enc_r_batch(self.Kr0[:self.m], self.current_mu_r())
        self._kr_dirty = False

    @staticmethod
    def _clip(v: torch.Tensor, lim: float) -> torch.Tensor:
        nrm = float(v.norm())
        return v * (lim / nrm) if nrm > lim else v

    def coord_silence(self) -> float:
        """Fraction of (slot update, coordinate) pairs that did not spike."""
        if self.spike_calls == 0:
            return 0.0
        return 1.0 - self.spike_coords / (self.spike_calls * self.d_model)

    # ------------------------------------------------------------------ read
    def read(self, S: torch.Tensor, R0: torch.Tensor, S0: torch.Tensor, batch: int = 512):
        """S: centred subject keys, R0: raw final residuals, S0: raw subject keys (all already
        ternary-encoded where key_mode says so). Returns (memory output, familiarity, best score)."""
        n = len(S)
        if self.m == 0:
            return torch.zeros(n, self.d_model), torch.zeros(n), torch.zeros(n)
        self._refresh_kr(force=True)
        mu_r = self.current_mu_r()
        Ks0, Ks, Kr, V = self.Ks0[:self.m], self.Ks[:self.m], self.Kr_cache[:self.m], self.V[:self.m]
        Ys, fams, amaxs = [], [], []
        for i in range(0, n, batch):
            sb, s0b = S[i:i + batch], S0[i:i + batch]
            rb = self._enc_r_batch(R0[i:i + batch], mu_r)
            ss = F.relu(sb @ Ks.T)
            sr = F.relu(rb @ Kr.T)
            a = (ss.pow(self.p) if self.p != 1 else ss) * sr
            a_max = a.max(dim=1, keepdim=True).values
            ew = torch.where(a > 0, torch.exp(self.beta * (a - a_max)), torch.zeros_like(a))
            w = ew / ew.sum(dim=1, keepdim=True).clamp(min=1e-8)
            Ys.append(w @ V)
            fams.append(F.relu(s0b @ Ks0.T).max(dim=1).values)
            amaxs.append(a_max.squeeze(1))
        return torch.cat(Ys), torch.cat(fams), torch.cat(amaxs)

    read_all = read

    # ------------------------------------------------------------------ write
    def write_one(self, s: torch.Tensor, r0: torch.Tensor, s0: torch.Tensor, target: torch.Tensor, t_pos: int) -> int:
        """Store target (a unit unembedding row) under the given keys at stream time t_pos. Returns 1 if
        anything was written, 0 if the write was skipped."""
        matched, j, y = False, -1, torch.zeros(self.d_model)
        r = self._enc_r_batch(r0.unsqueeze(0), self.current_mu_r()).squeeze(0)
        if self.m > 0:
            self._refresh_kr(force=False)
            ss = F.relu(self.Ks[:self.m] @ s)
            sr = F.relu(self.Kr_cache[:self.m] @ r)
            a = (ss.pow(self.p) if self.p != 1 else ss) * sr
            if (a > 0).any():
                ew = torch.where(a > 0, torch.exp(self.beta * (a - a.max())), torch.zeros_like(a))
                y = (ew / ew.sum().clamp(min=1e-8)) @ self.V[:self.m]
            refr = (int(t_pos) - self.t_slot[:self.m]).abs() > self.refractory
            cand = refr & (ss >= self.tau_s_m) & (sr >= self.tau_r_m)
            if cand.any():
                matched, j = True, int(torch.where(cand, a, torch.full_like(a, -1.0)).argmax())
            elif self.guard_mode and self.guard_route_sr is not None and self.update_mode != "delta":
                # Guard mode: route same-subject errors into an existing slot's integrator instead of
                # allocating a new slot, so one-shot distractors decay there.
                cand2 = refr & (ss >= self.tau_s_m) & (sr >= self.guard_route_sr)
                if cand2.any():
                    matched, j = True, int(torch.where(cand2, a, torch.full_like(a, -1.0)).argmax())

        e = target - y
        if matched and j >= 0:
            self.t_slot[j] = int(t_pos)
            if self.update_mode == "delta":
                self.V[j] = self._clip(self.V[j] + self.eta * e, 2.0)
                self.writes += 1
                self.updates += 1
                return 1
            if self.update_mode == "scalar_pesp":
                res = self._clip(self.beta_e * self.Res[j] + e, self.r_clip)
                self.Res[j] = res
                if float(res.norm()) > self.theta_upd:
                    self.V[j] = self._clip(self.V[j] + self.eta * res, 2.0)
                    self.Res[j] = 0.25 * res
                    self.writes += 1
                    self.updates += 1
                    return 1
                self.skips += 1
                return 0
            u = self.beta_e * self.Res[j] + e
            spk = torch.where(u.abs() > self.theta_sp, u.sign(), torch.zeros_like(u))
            n_spk = int((spk != 0).sum())
            self.spike_calls += 1
            self.spike_coords += n_spk
            self.Res[j] = self._clip(u - self.theta_sp * spk, self.r_clip)
            if n_spk > 0:
                self.V[j] = self._clip(self.V[j] + self.eta_sp * spk, 2.0)
                self.writes += 1
                self.updates += 1
                return 1
            self.skips += 1
            return 0

        if self.update_mode != "delta" and float(e.norm()) <= self.theta_e:
            self.skips += 1
            return 0
        if self.bg_bank is not None:
            # Background habituation: refuse a new slot whose subject key matches generic prose.
            if float((F.relu(self.bg_bank @ s0) >= self.thr_bg).float().mean()) > self.max_bg_rate:
                self.bg_skips += 1
                return 0
        if self.m >= len(self.Ks):
            raise RuntimeError(f"slot capacity exceeded ({self.m})")
        idx = self.m
        self.Ks0[idx], self.Ks[idx], self.Kr0[idx] = s0, s, r0
        self.r_sum += r0
        self.m += 1
        self.allocs += 1
        self.Kr_cache[idx] = self._enc_r_batch(r0.unsqueeze(0), self.current_mu_r()).squeeze(0)
        if self.online_mu_r:
            self._kr_dirty = True
            self._refresh_kr(force=False)
        v0 = tern_encode(target, self.k_v) if self.val_mode == "ternary" else target
        self.V[idx] = self._clip(self.eta * v0, 2.0)
        self.Res[idx].zero_()
        self.t_slot[idx] = int(t_pos)
        self.writes += 1
        return 1

    def write_batch(self, S, R0, S0, targets, t_pos_arr) -> None:
        for k in range(len(S)):
            self.write_one(S[k], R0[k], S0[k], targets[k], int(t_pos_arr[k]))
