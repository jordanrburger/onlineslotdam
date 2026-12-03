"""Fast CPU checks of the memory itself (no model download)."""
import torch
import torch.nn.functional as F

from onlineslotdam.memory import OnlineSlotDAM, gate_vec, tern_encode


def test_tern_encode_keeps_top_k_signs():
    x = torch.tensor([[0.1, -3.0, 2.0, 0.0, -0.5]])
    q = tern_encode(x, 2)
    assert torch.equal((q != 0).sum(1), torch.tensor([2]))
    assert torch.allclose(q * 2 ** 0.5, torch.tensor([[0.0, -1.0, 1.0, 0.0, 0.0]]))


def _keys(n, d, seed):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), dim=1)


def test_write_then_read_returns_stored_value():
    d, n = 64, 20
    S, R, V = _keys(n, 32, 0), _keys(n, d, 1), _keys(n, d, 2)
    mem = OnlineSlotDAM(torch.zeros(d), d, key_dim=32, online_mu_r=False, tau_s_m=0.99, tau_r_m=0.99)
    mem.write_batch(S, R, S, V, range(0, 100 * n, 100))
    assert mem.m == n
    Y, fam, _ = mem.read(S, R, S)
    assert torch.allclose(fam, torch.ones(n), atol=1e-5)
    assert (F.cosine_similarity(Y, V) > 0.99).all()


def test_delta_overwrite_and_gate():
    d = 64
    s, r = _keys(1, 32, 3), _keys(1, d, 4)
    old, new = _keys(1, d, 5), _keys(1, d, 6)
    mem = OnlineSlotDAM(torch.zeros(d), d, key_dim=32, online_mu_r=False)
    mem.write_one(s[0], r[0], s[0], old[0], 0)
    mem.write_one(s[0], r[0], s[0], new[0], 100)      # same keys outside the refractory window: update
    assert mem.m == 1 and mem.updates == 1
    Y, fam, _ = mem.read(s, r, s)
    assert F.cosine_similarity(Y, new).item() > 0.99
    other = _keys(1, 32, 7)
    _, fam_o, _ = mem.read(other, r, other)
    assert gate_vec(Y, fam_o, 0.7).abs().sum() == 0      # unfamiliar subject: gate stays closed


def test_background_filter_refuses_generic_subjects():
    d = 64
    bank = _keys(100, 32, 8)
    mem = OnlineSlotDAM(torch.zeros(d), d, key_dim=32, bg_bank=bank, thr_bg=0.9, max_bg_rate=0.0)
    assert mem.write_one(bank[0], _keys(1, d, 9)[0], bank[0], _keys(1, d, 10)[0], 0) == 0
    assert mem.bg_skips == 1 and mem.m == 0
