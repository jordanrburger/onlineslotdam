"""Calibration on the tuning world (seed 200) and evaluation on fresh worlds (seeds 0..4).

Nothing is ever tuned on an evaluation seed. Calibration picks, per key mode:
  read   b (memory gain as a fraction of the median final-residual norm) and thr_s0 (read gate),
         subject to the T4 neutrality bar (mean KL <= 0.0005, loss rise <= 0.005, top-1 changes <= 1%);
  match  tau_s_m / tau_r_m (when a write updates an existing slot instead of allocating one);
  spike  the one-shot and the guard-mode LIF parameters (beta_e, theta_sp, eta_sp).
"""
from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np
import torch

from . import world as W
from .cache import Cache, Views
from .keynet import center_keys, load_keynet, project
from .memory import OnlineSlotDAM, gate_vec, tern_encode
from .models import ModelSpec, load_model_and_tok, pick_device, workspace
from .scoring import (Head, agg_dict, fact_rows, key_geometry, mean_cons, mean_rels, noise_stream,
                      score_facts, t4_base, t4_kl)

ARMS = (
    # name, key_mode, val_mode, update_mode, background filter
    ("Float-Delta", "float", "float", "delta", True),
    ("Spike-PESP", "float", "float", "spike_pesp", True),
    ("Ternary-Spike", "ternary", "ternary", "spike_pesp", True),
    ("Ablation-NoBgFilter", "float", "float", "delta", False),
)


# Calibration search grids. "cross-model" is the grid of the Qwen2.5-1.5B / Gemma 3 1B study;
# "gemma270m" is the (finer) grid of the original Gemma 3 270M study. Spike thresholds in the
# cross-model grid are scaled by sqrt(640 / d_model); the 270M grid is already at d_model = 640.
GRIDS = {
    "cross-model": {
        "float": dict(b=(0.06, 0.08, 0.10), thr=(0.68, 0.72, 0.74, 0.78), min_ident=0.90, tbg_floor=0.66,
                      ts=(0.68, 0.75), tr=(0.15, 0.25), one_shot=(0.025, 0.04),
                      guard_be=(0.75, 0.90), guard_th=(0.085, 0.11, 0.14), scale_spikes=True),
        "ternary": dict(b=(0.06, 0.08, 0.10, 0.12), thr=(0.52, 0.56, 0.60, 0.64), min_ident=0.88, tbg_floor=0.45,
                        ts=(0.48, 0.56), tr=(0.12, 0.20), one_shot=(0.025, 0.04),
                        guard_be=(0.75, 0.90), guard_th=(0.085, 0.11, 0.14), scale_spikes=True),
    },
    "gemma270m": {
        "float": dict(b=(0.06, 0.08), thr=(0.68, 0.70, 0.72, 0.74, 0.78), min_ident=0.94, tbg_floor=0.66,
                      ts=(0.68, 0.75), tr=(0.15, 0.25), one_shot=(0.02, 0.035),
                      guard_be=(0.65, 0.80, 0.90), guard_th=(0.06, 0.085, 0.11, 0.14), scale_spikes=False),
        "ternary": dict(b=(0.06, 0.08, 0.10), thr=(0.52, 0.56, 0.60, 0.64, 0.68), min_ident=0.90, tbg_floor=0.35,
                        ts=(0.48, 0.56, 0.64), tr=(0.06, 0.12, 0.20), one_shot=(0.02, 0.035),
                        guard_be=(0.65, 0.80, 0.90), guard_th=(0.06, 0.085, 0.11, 0.14), scale_spikes=False),
    },
}


def calib_path(spec: ModelSpec) -> str:
    return os.path.join(workspace(spec), "calib.pt")


def _mem(spec, mu_r_init, km, vm, um, bg, thr_bg, **kw):
    return OnlineSlotDAM(mu_r_init, spec.d_model, key_mode=km, val_mode=vm, update_mode=um, bg_bank=bg,
                         thr_bg=thr_bg, max_bg_rate=0.002, k_s=spec.k_s, k_r=spec.k_r, k_v=spec.k_v, **kw)


def _layout(cache, V, head, seed):
    """Positions and targets shared by tuning and evaluation for one world."""
    allf = list(range(len(W.RELS) * W.N_PEOPLE))
    L = {"st_pos": np.concatenate([V.stmt[f] for f in allf])}
    L["T_st"] = head.U[torch.as_tensor(cache.ids[L["st_pos"] + 1])]
    upd_facts, rest_facts, p_fs, d_fs, newt, oldt, fake_t, raw = noise_stream(cache, V, seed)
    t_base = int(L["st_pos"].max()) + 100
    L["noise"] = [(px, tx, t_base + 20 * i) for i, (px, tx) in enumerate(raw)]   # monotonic stream clock
    L.update(newt=newt, oldt=oldt, fake_t=fake_t)
    L["upd_pos"] = np.array([int(V.upd[f][0]) for f in upd_facts], dtype=np.int64)
    L["T_upd"] = head.U[torch.as_tensor([newt[f] for f in upd_facts])]
    for name, fs in (("u", upd_facts), ("p", p_fs), ("d", d_fs), ("r", rest_facts)):
        L[name + "_rows"] = fact_rows(V, fs, views=("held",))
        L[name + "_pos"] = np.array([r[0] for r in L[name + "_rows"]], dtype=np.int64)
    L["pos_t4"] = cache.pos("t4")[:20000]
    return L


def tune(spec: ModelSpec, key_seeds=(0, 1, 2), out_dir: str = "runs", log=print) -> dict:
    t0 = time.time()
    dev = pick_device()
    _, model = load_model_and_tok(spec, dev)
    head = Head(model, dev)
    c200 = Cache(spec, W.VAL_SEED)
    V = Views(c200)
    scale = float(c200.st["final_norm_median"])
    allf = list(range(len(W.RELS) * W.N_PEOPLE))
    ps_first = np.array([int(V.stmt[f][0]) for f in allf], dtype=np.int64)
    Lw = _layout(c200, V, head, W.VAL_SEED)
    st_pos, T_st = Lw["st_pos"], Lw["T_st"]

    R0 = torch.nn.functional.normalize(c200.Hf.float(), dim=1)
    mu_r_init = R0[ps_first].mean(0)
    unrel_bg_pos = c200.pos("unrel")[:2048]
    calib = {"mu_r_init": mu_r_init, "mu_s": {}, "bg_raw": {}}
    s0_map, s_map = {}, {}
    for ns in key_seeds:
        S0_ns = project(load_keynet(spec, ns), c200, spec)
        ms = S0_ns[ps_first].mean(0)
        calib["mu_s"][str(ns)] = ms
        calib["bg_raw"][str(ns)] = S0_ns[unrel_bg_pos].contiguous()
        s0_map[ns], s_map[ns] = S0_ns, center_keys(S0_ns, ms)
    torch.save(calib, calib_path(spec))
    ns0 = key_seeds[0]
    S0, S, bg_raw = s0_map[ns0], s_map[ns0], calib["bg_raw"][str(ns0)]

    # surprise threshold for the T3 write rule: highest tau at which >= 85% of statement tokens are surprising
    st_loss = head.score(c200.hf(st_pos), c200.ids[st_pos + 1], chunk=256)["loss"]
    tau_surp = 4.0
    for tau in (6.0, 5.0, 4.0, 3.0, 2.0):
        if float((st_loss > tau).mean()) >= 0.85:
            tau_surp = tau
            break

    ev_rows = fact_rows(V, allf, views=("ident", "held"))
    ev_pos = np.array([r[0] for r in ev_rows], dtype=np.int64)
    base4 = t4_base(head, c200, Lw["pos_t4"])
    u_rows, u_pos, r_rows, r_pos = Lw["u_rows"], Lw["u_pos"], Lw["r_rows"], Lw["r_pos"]
    p_rows, p_pos, d_rows, d_pos = Lw["p_rows"], Lw["p_pos"], Lw["d_rows"], Lw["d_pos"]
    upd_pos, T_upd, newt, oldt = Lw["upd_pos"], Lw["T_upd"], Lw["newt"], Lw["oldt"]

    chosen = {}
    for km, G in GRIDS[spec.grid].items():
        bs, thrs, min_ident = G["b"], G["thr"], G["min_ident"]
        dim_scale = (640.0 / spec.d_model) ** 0.5 if G["scale_spikes"] else 1.0
        enc = (lambda X: tern_encode(X, spec.k_s)) if km == "ternary" else (lambda X: X)
        S_e, S0_e, bg_e = enc(S), enc(S0), enc(bg_raw)

        best_read = None
        for thr in thrs:
            tbg = max(G["tbg_floor"], thr - 0.04)
            mc = _mem(spec, mu_r_init, km, km, "delta", bg_e, tbg, tau_s_m=0.99, tau_r_m=0.99)
            mc.write_batch(S_e[st_pos], R0[st_pos], S0_e[st_pos], T_st, st_pos)
            Y_ev, f_ev, _ = mc.read(S_e[ev_pos], R0[ev_pos], S0_e[ev_pos])
            pt = Lw["pos_t4"]
            Y_t4, f_t4, _ = mc.read(S_e[pt], R0[pt], S0_e[pt])
            for b in bs:
                alpha = b * scale
                t4m = t4_kl(head, base4, gate_vec(Y_t4, f_t4, thr) * alpha)
                if t4m["loss_rise_rel"] <= 0.005 and t4m["top1_changed"] <= 0.01 and t4m["mean_kl"] <= 0.0005:
                    ev = score_facts(head, c200, V, ev_rows, gate_vec(Y_ev, f_ev, thr) * alpha, views=("ident", "held"))
                    cand = {"b": b, "thr_s0": thr, "thr_bg": tbg, "alpha": alpha, "ident": mean_rels(ev["ident"]),
                            "held_free": mean_rels(ev["held"]), "held_cons": mean_cons(ev["held"]),
                            "bg_skips": mc.bg_skips, **t4m}
                    key = (cand["held_free"], cand["held_cons"], -cand["mean_kl"], -thr)
                    if best_read is None or key > best_read["_key"]:
                        cand["_key"] = key
                        best_read = cand
        assert best_read is not None, f"no read setting met the T4 bar for {km} on the tuning world"
        best_read.pop("_key")
        thr_s0, thr_bg, alpha_s = best_read["thr_s0"], best_read["thr_bg"], best_read["alpha"]

        ts_grid, tr_grid = G["ts"], G["tr"]
        best_match = None
        for ts_m, tr_m in itertools.product(ts_grid, tr_grid):
            m1 = _mem(spec, mu_r_init, km, km, "delta", bg_e, thr_bg, tau_s_m=ts_m, tau_r_m=tr_m)
            m1.write_batch(S_e[st_pos], R0[st_pos], S0_e[st_pos], T_st, st_pos)
            Y1, f1, _ = m1.read(S_e[ev_pos], R0[ev_pos], S0_e[ev_pos])
            ev1 = score_facts(head, c200, V, ev_rows, gate_vec(Y1, f1, thr_s0) * alpha_s, views=("ident", "held"))
            id_f = mean_rels(ev1["ident"])
            if id_f < min_ident:
                continue
            m2 = m1.clone()
            m2.write_batch(S_e[upd_pos], R0[upd_pos], S0_e[upd_pos], T_upd, upd_pos)
            Yu, fu, _ = m2.read(S_e[u_pos], R0[u_pos], S0_e[u_pos])
            Yr, fr, _ = m2.read(S_e[r_pos], R0[r_pos], S0_e[r_pos])
            Yg_u = gate_vec(Yu, fu, thr_s0) * alpha_s
            on = mean_rels(score_facts(head, c200, V, u_rows, Yg_u, truth=newt, views=("held",))["held"], ("city", "job"))
            oo = mean_rels(score_facts(head, c200, V, u_rows, Yg_u, truth=oldt, views=("held",))["held"], ("city", "job"))
            un = mean_rels(score_facts(head, c200, V, r_rows, gate_vec(Yr, fr, thr_s0) * alpha_s, views=("held",))["held"])
            sc = on - 0.5 * oo + 0.5 * un
            cand = {"tau_s_m": ts_m, "tau_r_m": tr_m, "t1_ident": id_f, "t1_held_free": mean_rels(ev1["held"]),
                    "t2_over_new": on, "t2_over_old": oo, "t2_untouch": un, "score": sc}
            if best_match is None or sc > best_match["score"]:
                best_match = cand
        assert best_match is not None, f"no match setting met the ident bar for {km} on the tuning world"
        ts_m, tr_m = best_match["tau_s_m"], best_match["tau_r_m"]

        best_1shot = None
        for th_base, mul in itertools.product(G["one_shot"], (1.0, 1.4)):
            th_sp = th_base * dim_scale
            m_sp = _mem(spec, mu_r_init, km, km, "spike_pesp", bg_e, thr_bg, tau_s_m=ts_m, tau_r_m=tr_m,
                        beta_e=0.5, theta_sp=th_sp, eta_sp=th_sp * mul)
            m_sp.write_batch(S_e[st_pos], R0[st_pos], S0_e[st_pos], T_st, st_pos)
            m_sp.write_batch(S_e[upd_pos], R0[upd_pos], S0_e[upd_pos], T_upd, upd_pos)
            Yu, fu, _ = m_sp.read(S_e[u_pos], R0[u_pos], S0_e[u_pos])
            on = mean_rels(score_facts(head, c200, V, u_rows, gate_vec(Yu, fu, thr_s0) * alpha_s, truth=newt,
                                       views=("held",))["held"], ("city", "job"))
            if best_1shot is None or on > best_1shot["over_new"]:
                best_1shot = {"beta_e": 0.5, "theta_sp": th_sp, "eta_sp": th_sp * mul, "over_new": on}

        base_sp = _mem(spec, mu_r_init, km, km, "spike_pesp", bg_e, thr_bg, tau_s_m=ts_m, tau_r_m=tr_m,
                       beta_e=0.5, theta_sp=best_1shot["theta_sp"], eta_sp=best_1shot["eta_sp"], guard_mode=True)
        base_sp.write_batch(S_e[st_pos], R0[st_pos], S0_e[st_pos], T_st, st_pos)
        best_guard = None
        for be, th_base, mul in itertools.product(G["guard_be"], G["guard_th"], (1.0, 1.5)):
            th_sp = th_base * dim_scale
            mn = base_sp.clone()
            mn.beta_e, mn.theta_sp, mn.eta_sp = be, th_sp, th_sp * mul
            mn.spike_calls = mn.spike_coords = 0
            for px, tx, tp in Lw["noise"]:
                mn.write_one(S_e[px], R0[px], S0_e[px], head.U[tx], tp)
            Yp, fp, _ = mn.read(S_e[p_pos], R0[p_pos], S0_e[p_pos])
            Yd, fd, _ = mn.read(S_e[d_pos], R0[d_pos], S0_e[d_pos])
            on = mean_rels(score_facts(head, c200, V, p_rows, gate_vec(Yp, fp, thr_s0) * alpha_s, truth=newt,
                                       views=("held",))["held"], ("city", "job"))
            dk = mean_rels(score_facts(head, c200, V, d_rows, gate_vec(Yd, fd, thr_s0) * alpha_s, truth=oldt,
                                       views=("held",))["held"], ("city", "job"))
            sc = 0.5 * on + 0.5 * dk
            if best_guard is None or sc > best_guard["score"]:
                best_guard = {"beta_e": be, "theta_sp": th_sp, "eta_sp": th_sp * mul, "over_new": on,
                              "distract_keep": dk, "coord_silence": mn.coord_silence(), "score": sc}

        chosen[km] = {"read": best_read, "match": best_match, "spike_1shot": best_1shot, "spike_guard": best_guard}
        log(f"[tune {spec.tag} {km:7s}] b={best_read['b']} thr={thr_s0} thr_bg={thr_bg:.2f} "
            f"held={best_read['held_free']:.3f} kl={best_read['mean_kl']:.5f} | match=({ts_m},{tr_m}) "
            f"ident={best_match['t1_ident']:.3f} | guard new={best_guard['over_new']:.3f} keep={best_guard['distract_keep']:.3f}")

    out = {"model": spec.tag, "grid": spec.grid, "val_seed": W.VAL_SEED, "key_seeds": list(key_seeds), "tau_surp": tau_surp,
           "chosen": chosen, "secs": round(time.time() - t0, 2)}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(out_dir, f"tuning_{spec.tag}.json"), "w"), indent=2)
    return out


def _t3_stream(head, cache, mem, un_pos, S_e, R0, S0_e, tau_surp, ev_rows, ev_pos, V, thr_s0, alpha):
    """Stream 16k unrelated tokens; write a token only if it is surprising with the memory attached."""
    base_loss = head.score(cache.hf(un_pos), cache.ids[un_pos + 1], chunk=256)["loss"]
    cand = np.where(base_loss > tau_surp)[0]
    w0, bg0 = mem.writes, mem.bg_skips
    for ci in cand:
        p = int(un_pos[ci])
        Y1, fam1, _ = mem.read(S_e[p:p + 1], R0[p:p + 1], S0_e[p:p + 1])
        yg1 = gate_vec(Y1, fam1, thr_s0) * alpha
        if float(yg1.norm()) == 0.0:
            loss_e = float(base_loss[ci])
        else:
            loss_e = float(head.score(cache.hf(np.array([p])), np.array([cache.ids[p + 1]]), yg1, chunk=256)["loss"][0])
        if loss_e > tau_surp:
            mem.write_one(S_e[p], R0[p], S0_e[p], head.U[int(cache.ids[p + 1])], p)
    Yv, famv, _ = mem.read(S_e[ev_pos], R0[ev_pos], S0_e[ev_pos])
    ev = score_facts(head, cache, V, ev_rows, gate_vec(Yv, famv, thr_s0) * alpha, views=("held",))
    return {"added_writes": int(mem.writes - w0), "added_bg_skips": int(mem.bg_skips - bg0), "surp_cand": int(len(cand)),
            "held_free": mean_rels(ev["held"]), "held_cons": mean_cons(ev["held"])}


def eval_seed(spec: ModelSpec, seed: int, head: Head, calib, cfg, tau_surp: float, log=print) -> dict:
    key_seeds = sorted(int(k) for k in calib["mu_s"])
    net_seed = key_seeds[seed % len(key_seeds)]      # seeds 0..4 with 3 KeyNets: 0,1,2,0,1
    cache = Cache(spec, seed)
    V = Views(cache)
    scale = float(cache.st["final_norm_median"])
    S0 = project(load_keynet(spec, net_seed), cache, spec)
    S = center_keys(S0, calib["mu_s"][str(net_seed)])
    R0 = torch.nn.functional.normalize(cache.Hf.float(), dim=1)
    mu_r_init, bg_raw = calib["mu_r_init"], calib["bg_raw"][str(net_seed)]
    allf = list(range(len(W.RELS) * W.N_PEOPLE))
    Lw = _layout(cache, V, head, seed)
    st_pos, T_st = Lw["st_pos"], Lw["T_st"]
    ev_rows = fact_rows(V, allf, views=("ident", "same", "held"))
    ev_pos = np.array([r[0] for r in ev_rows], dtype=np.int64)
    pos_t4 = Lw["pos_t4"]
    base4 = t4_base(head, cache, pos_t4)
    pos_un = cache.pos("unrel")[:16000]
    enc_cache = {"float": (S, S0, bg_raw),
                 "ternary": (tern_encode(S, spec.k_s), tern_encode(S0, spec.k_s), tern_encode(bg_raw, spec.k_s))}

    geom, arms = {}, {}
    for arm, km, vm, um, use_bg in ARMS:
        S_e, S0_e, bg_e = enc_cache[km]
        ck = cfg[km]
        thr_s0, thr_bg = ck["read"]["thr_s0"], ck["read"]["thr_bg"]
        alpha = ck["read"]["b"] * scale
        upd_kw = ({k: ck["spike_1shot"][k] for k in ("beta_e", "theta_sp", "eta_sp")} if um == "spike_pesp" else {})
        mem = _mem(spec, mu_r_init, km, vm, um, bg_e if use_bg else None, thr_bg,
                   tau_s_m=ck["match"]["tau_s_m"], tau_r_m=ck["match"]["tau_r_m"], **upd_kw)
        mem.write_batch(S_e[st_pos], R0[st_pos], S0_e[st_pos], T_st, st_pos)
        if km not in geom:
            geom[km] = key_geometry(V, S_e, mem._enc_r_batch(R0, mem.current_mu_r()))

        Y_ev, f_ev, _ = mem.read(S_e[ev_pos], R0[ev_pos], S0_e[ev_pos])
        Y_t4, f_t4, _ = mem.read(S_e[pos_t4], R0[pos_t4], S0_e[pos_t4])
        ev_t1 = score_facts(head, cache, V, ev_rows, gate_vec(Y_ev, f_ev, thr_s0) * alpha)
        t4m = t4_kl(head, base4, gate_vec(Y_t4, f_t4, thr_s0) * alpha)

        # T2: one-shot overwrite
        m2 = mem.clone()
        m2.write_batch(S_e[Lw["upd_pos"]], R0[Lw["upd_pos"]], S0_e[Lw["upd_pos"]], Lw["T_upd"], Lw["upd_pos"])
        up, rp = Lw["u_pos"], Lw["r_pos"]
        Yu, fu, _ = m2.read(S_e[up], R0[up], S0_e[up])
        Yr, fr, _ = m2.read(S_e[rp], R0[rp], S0_e[rp])
        Yg_u = gate_vec(Yu, fu, thr_s0) * alpha
        ev_on = score_facts(head, cache, V, Lw["u_rows"], Yg_u, truth=Lw["newt"], views=("held",))
        ev_oo = score_facts(head, cache, V, Lw["u_rows"], Yg_u, truth=Lw["oldt"], views=("held",))
        ev_un = score_facts(head, cache, V, Lw["r_rows"], gate_vec(Yr, fr, thr_s0) * alpha, views=("held",))

        # T2-noise: three true updates vs one fake distractor, in guard mode
        mn = mem.clone()
        mn.guard_mode = True
        mn.spike_calls = mn.spike_coords = 0
        if um == "spike_pesp":
            mn.beta_e, mn.theta_sp, mn.eta_sp = (ck["spike_guard"][k] for k in ("beta_e", "theta_sp", "eta_sp"))
        for px, tx, tp in Lw["noise"]:
            mn.write_one(S_e[px], R0[px], S0_e[px], head.U[tx], tp)
        pp, dp = Lw["p_pos"], Lw["d_pos"]
        Yp, fp, _ = mn.read(S_e[pp], R0[pp], S0_e[pp])
        Yd, fd, _ = mn.read(S_e[dp], R0[dp], S0_e[dp])
        ev_pn = score_facts(head, cache, V, Lw["p_rows"], gate_vec(Yp, fp, thr_s0) * alpha, truth=Lw["newt"], views=("held",))
        ev_dk = score_facts(head, cache, V, Lw["d_rows"], gate_vec(Yd, fd, thr_s0) * alpha, truth=Lw["oldt"], views=("held",))
        ev_dc = score_facts(head, cache, V, Lw["d_rows"], gate_vec(Yd, fd, thr_s0) * alpha, truth=Lw["fake_t"], views=("held",))

        # T3: 16k-token unrelated stream
        t3m = _t3_stream(head, cache, mem.clone(), pos_un, S_e, R0, S0_e, tau_surp, ev_rows, ev_pos, V, thr_s0, alpha)

        arms[arm] = {
            "slots": mem.m, "bg_skips_t1": mem.bg_skips, "t1_updates": mem.updates, "t1_skips": mem.skips,
            "t1": {v: {"free": mean_rels(ev_t1[v]), "cons": mean_cons(ev_t1[v])} for v in ("ident", "same", "held")},
            "t4": t4m,
            "t2": {"over_new": mean_rels(ev_on["held"], ("city", "job")), "over_old": mean_rels(ev_oo["held"], ("city", "job")),
                   "untouched_free": mean_rels(ev_un["held"])},
            "t2_noise": {"over_new": mean_rels(ev_pn["held"], ("city", "job")),
                         "distract_keep": mean_rels(ev_dk["held"], ("city", "job")),
                         "distract_corrupt": mean_rels(ev_dc["held"], ("city", "job")),
                         "silence": mn.coord_silence() if um == "spike_pesp" else 0.0},
            "t3": t3m,
        }
        a = arms[arm]
        log(f"  [{spec.tag} s{seed}] {arm:20s} slots={mem.m} ident={a['t1']['ident']['free']:.3f} "
            f"held={a['t1']['held']['free']:.3f} T2={a['t2']['over_new']:.3f} "
            f"noise={a['t2_noise']['over_new']:.3f}/{a['t2_noise']['distract_keep']:.3f} "
            f"T3={t3m['held_free']:.3f} T4={t4m['mean_kl']:.5f}")
    return {"key_seed": net_seed, "v1_geom": geom, "arms": arms}


def evaluate(spec: ModelSpec, seeds=W.EVAL_SEEDS, tuning_path: str | None = None, out_dir: str = "runs", log=print) -> dict:
    t0 = time.time()
    tuning = json.load(open(tuning_path or os.path.join(out_dir, f"tuning_{spec.tag}.json")))
    calib = torch.load(calib_path(spec), map_location="cpu", weights_only=False)
    dev = pick_device()
    _, model = load_model_and_tok(spec, dev)
    head = Head(model, dev)
    per_seed = {}
    for s in seeds:
        ts = time.time()
        per_seed[str(s)] = eval_seed(spec, s, head, calib, tuning["chosen"], tuning["tau_surp"], log=log)
        log(f"seed {s} done in {time.time() - ts:.1f}s")
    summary = {"v1_geom": agg_dict([per_seed[str(s)]["v1_geom"] for s in seeds]),
               "arms": {a[0]: agg_dict([per_seed[str(s)]["arms"][a[0]] for s in seeds]) for a in ARMS}}
    out = {"model": spec.tag, "hf_id": spec.hf_id, "seeds": list(seeds), "summary": summary, "per_seed": per_seed,
           "secs": round(time.time() - t0, 2)}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(out_dir, f"eval_{spec.tag}.json"), "w"), indent=2)
    return out
