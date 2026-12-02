"""
Mamba -> BiMamba -> MambaDNA, as in Caduceus (Schiff et al., 2024).

  Mamba     : causal selective state-space block (Gu & Dao, 2023), pure PyTorch.
  BiMamba   : forward Mamba + Mamba run on the flipped sequence, outputs added,
              in_proj / out_proj weights tied between the two directions.
  MambaDNA  : RC-equivariant wrapper. Splits channels in two halves, runs ONE
              shared BiMamba (width D/2) on the first half and on RC(second half),
              applies RC to the second output, concatenates.

Shapes: x is (B, L, D) everywhere.
RC on hidden states = flip the sequence axis AND the channel axis.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rc(x: torch.Tensor) -> torch.Tensor:
    """Reverse-complement on hidden states: flip sequence (-2) and channels (-1)."""
    return x.flip(dims=(-2, -1))


# --------------------------------------------------------------------------- #
# 1. Mamba
# --------------------------------------------------------------------------- #
def selective_scan(u, delta, A, B, C, D):
    """
    Reference (sequential) selective scan.
        h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t
        y_t = C_t . h_t + D * u_t
    u, delta: (b, l, d)   A: (d, n)   B, C: (b, l, n)   D: (d,)
    O(L) in time and memory, but a Python loop: fine for tests, slow for L ~ 1e5.
    For real training use mamba_ssm.ops.selective_scan_interface.selective_scan_fn.
    """
    b, l, d = u.shape
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for t in range(l):
        dA = torch.exp(delta[:, t].unsqueeze(-1) * A)                         # (b, d, n)
        dBu = delta[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)
        h = dA * h + dBu
        ys.append((h * C[:, t].unsqueeze(1)).sum(-1))                         # (b, d)
    return torch.stack(ys, dim=1) + u * D


class Mamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto",
                 dt_min=1e-3, dt_max=1e-1, dt_init_floor=1e-4, bias=False, conv_bias=True):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=bias)        # -> (x, z)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=conv_bias)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

        # dt init: softplus(bias) is log-uniform in [dt_min, dt_max]
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))        # inverse softplus

        # S4D-real init: A = -[1, 2, ..., n], same for every channel
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

    def forward(self, x):                                                      # (B, L, d_model)
        L = x.shape[1]
        x, z = self.in_proj(x).chunk(2, dim=-1)                                # (B, L, d_inner) each
        x = self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2)            # causal depthwise conv
        x = F.silu(x)

        dt, Bm, Cm = torch.split(self.x_proj(x),
                                 [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                                      # (B, L, d_inner)
        A = -torch.exp(self.A_log.float())                                     # (d_inner, n)

        y = selective_scan(x, dt, A, Bm, Cm, self.D)
        y = y * F.silu(z)                                                      # gating
        return self.out_proj(y)                                                # (B, L, d_model)


# --------------------------------------------------------------------------- #
# 2. BiMamba
# --------------------------------------------------------------------------- #
class BiMamba(nn.Module):
    def __init__(self, d_model, tie_weights=True, **mamba_kwargs):
        super().__init__()
        self.mamba_fwd = Mamba(d_model, **mamba_kwargs)
        self.mamba_rev = Mamba(d_model, **mamba_kwargs)
        if tie_weights:  # tie in/out projections (where most of the parameters live)
            for name in ("in_proj", "out_proj"):
                fwd, rev = getattr(self.mamba_fwd, name), getattr(self.mamba_rev, name)
                rev.weight = fwd.weight
                rev.bias = fwd.bias

    def forward(self, x):                                                      # (B, L, d_model)
        out = self.mamba_fwd(x)
        out_rev = self.mamba_rev(x.flip(dims=(1,))).flip(dims=(1,))            # run right-to-left
        return out + out_rev


# --------------------------------------------------------------------------- #
# 3. MambaDNA
# --------------------------------------------------------------------------- #
class MambaDNA(nn.Module):
    """RC-equivariant: MambaDNA(rc(x)) == rc(MambaDNA(x)), for x of shape (B, L, D)."""

    def __init__(self, d_model, **bimamba_kwargs):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even (two channel halves)"
        self.bimamba = BiMamba(d_model // 2, **bimamba_kwargs)                 # shared by both halves

    def forward(self, x):
        x_a, x_b = x.chunk(2, dim=-1)                                          # (B, L, D/2) each
        out_a = self.bimamba(x_a)
        out_b = rc(self.bimamba(rc(x_b)))                                      # RC -> BiMamba -> RC
        return torch.cat([out_a, out_b], dim=-1)                               # (B, L, D)


# --------------------------------------------------------------------------- #
# Self-tests
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, D = 2, 12, 16

    # --- shapes
    x = torch.randn(B, L, D)
    assert Mamba(D)(x).shape == (B, L, D)
    assert BiMamba(D)(x).shape == (B, L, D)
    assert MambaDNA(D)(x).shape == (B, L, D)
    print("shapes OK")

    # --- Mamba is causal: changing x[t] must not change outputs before t
    m = Mamba(D).eval()
    x2 = x.clone(); x2[:, 7:] += torch.randn(B, L - 7, D)
    print("Mamba causal:", torch.allclose(m(x)[:, :7], m(x2)[:, :7], atol=1e-6))

    # --- BiMamba is NOT causal (it sees both sides)
    bm = BiMamba(D).eval()
    print("BiMamba non-causal:", not torch.allclose(bm(x)[:, :7], bm(x2)[:, :7], atol=1e-6))

    # --- weight tying
    assert bm.mamba_fwd.in_proj.weight is bm.mamba_rev.in_proj.weight
    assert bm.mamba_fwd.out_proj.weight is bm.mamba_rev.out_proj.weight
    print("BiMamba tied in/out projections OK")

    # --- RC equivariance: MambaDNA yes, plain BiMamba no
    mdna = MambaDNA(D).eval()
    with torch.no_grad():
        err_dna = (mdna(rc(x)) - rc(mdna(x))).abs().max().item()
        err_bi = (bm(rc(x)) - rc(bm(x))).abs().max().item()
    print(f"MambaDNA  max|f(rc(x)) - rc(f(x))| = {err_dna:.2e}   (should be ~0)")
    print(f"BiMamba   max|f(rc(x)) - rc(f(x))| = {err_bi:.2e}   (not equivariant)")

    # --- end to end with the RC-equivariant token embedding from the paper
    V = 4                                                                      # A, C, G, T
    emb = nn.Linear(V, D // 2, bias=False)
    P = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
                     dtype=torch.float32)                                      # A<->T, C<->G

    def rc_tokens(X):                                                          # one-hot (B, L, V)
        return X.flip(dims=(1,)) @ P

    def embed_rce(X):                                                          # concat[Emb(X), RC(Emb(RC(X)))]
        return torch.cat([emb(X), rc(emb(rc_tokens(X)))], dim=-1)

    X = F.one_hot(torch.randint(0, V, (B, L)), V).float()
    with torch.no_grad():
        h = embed_rce(X)
        err_emb = (embed_rce(rc_tokens(X)) - rc(h)).abs().max().item()
        err_e2e = (mdna(embed_rce(rc_tokens(X))) - rc(mdna(h))).abs().max().item()
    print(f"embedding equivariance error      = {err_emb:.2e}")
    print(f"embedding + MambaDNA error        = {err_e2e:.2e}")