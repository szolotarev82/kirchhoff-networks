import time
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# 1. CORE KIRCHHOFF-BECKMANN OPERATORS & THEOREM VERIFICATION (THEOREMS 1, 2, 4)
# ============================================================================

def kirchhoff_equilibrium(c, lam=None, k=1.5):
    """Closed-form minimizer of (1/k) * sum lambda_i * c_i * P_i^k on simplex."""
    inv_km1 = -1.0 / (k - 1.0)
    if lam is None:
        lam = [1.0] * len(c)
    g = [(l * ci) ** inv_km1 for l, ci in zip(lam, c)]
    s = sum(g)
    return [gi / s for gi in g]

def softmax_temperature(c, temp=1.0):
    min_c = min(c)
    exps = [math.exp(max(-700.0, -(ci - min_c) / temp)) for ci in c]
    s = sum(exps)
    if s == 0.0:
        return [1.0 / len(c)] * len(c)
    return [e / s for e in exps]

class GroundedGKAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, log_g0, group_size, gamma, delta=1e-4, eps=1e-6):
        B, D = x.shape
        G = D // group_size
        xg = x.view(B, G, group_size)
        rms = torch.sqrt(torch.mean(xg * xg, dim=-1, keepdim=True) + eps)
        z = xg / rms
        c = F.softplus(-z) + delta
        cond = 1.0 / (c * c)
        g0 = torch.exp(torch.clamp(log_g0, -3.0, 1.5))
        denom = g0 + torch.sum(cond, dim=-1, keepdim=True)
        p = cond / denom
        y = (gamma * p).view(B, D)
        ctx.save_for_backward(xg, rms, z, c, p, log_g0)
        ctx.group_size = group_size
        ctx.gamma = gamma
        return y

    @staticmethod
    def backward(ctx, grad_y):
        xg, rms, z, c, p, log_g0 = ctx.saved_tensors
        B, G, N = xg.shape
        gy = grad_y.view(B, G, N) * ctx.gamma
        dot_pg = torch.sum(p * gy, dim=-1, keepdim=True)
        p0 = torch.clamp(1.0 - torch.sum(p, dim=-1, keepdim=True), min=0.0)

        grad_log_g0 = torch.sum(-p0 * dot_pg)
        if log_g0.item() <= -3.0 or log_g0.item() >= 1.5:
            grad_log_g0 = torch.zeros_like(grad_log_g0)

        grad_z = (2.0 * torch.sigmoid(-z) / c) * p * (gy - dot_pg)
        dot_xz = torch.sum(xg * grad_z, dim=-1, keepdim=True)
        grad_xg = grad_z / rms - xg * (dot_xz / (N * (rms ** 3)))
        return grad_xg.view(B, G * N), grad_log_g0, None, None, None, None

def verify_all_theorems():
    c = [0.5, 2.0, 7.5, 19.0, 42.0]
    lam = [1.0, 1.5, 0.8, 2.2, 1.1]
    p_base = kirchhoff_equilibrium(c, lam, k=1.5)
    for alpha in [1e-4, 0.01, 100.0, 1e5]:
        p_scaled = kirchhoff_equilibrium([alpha * ci for ci in c], lam, k=1.5)
        assert max(abs(a - b) for a, b in zip(p_base, p_scaled)) < 1e-13

    k, c_ref = 1.5, 2.5
    tilde_lam = [(l ** (1.0 / (k - 1.0))) * ((ci / c_ref) ** ((2.0 - k) / (k - 1.0))) for l, ci in zip(lam, c)]
    p_ohm = kirchhoff_equilibrium(c, tilde_lam, k=2.0)
    assert max(abs(a - b) for a, b in zip(p_base, p_ohm)) < 1e-13

    x = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    log_g0 = torch.tensor(-0.4, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda inp, lg: GroundedGKAFn.apply(inp, lg, 8, 4.5, 1e-4, 1e-6),
        (x, log_g0),
        eps=1e-6,
        atol=1e-5,
    )
    assert ok
    print("[Verified] Theorems 1, 2 & 4 passed exact mathematical & gradcheck verification.")
# ============================================================================
# 2. EXPERIMENT 1: PHASE CURVE k_opt(p) & 10^6x SCALE INVARIANCE
# ============================================================================

def solve_barrier_dag(p_ord, k_val):
    caps = [105.0, 102.0, 108.0, 112.0]
    weights = [1.0, 1.3, 1.1, 1.8]
    total_flow = 100.0
    f = [25.0, 25.0, 25.0, 25.0]

    for it in range(1, 501):
        c = [w * (max(1e-4, 1.0 - fi / cap) ** (-p_ord)) for w, fi, cap in zip(weights, f, caps)]
        lam = [(total_flow / max(fi, 1e-4)) ** (k_val - 1.0) for fi in f]
        p_share = kirchhoff_equilibrium(c, lam, k_val)
        phi = [total_flow * ps for ps in p_share]
        if max(abs(ph - fi) for ph, fi in zip(phi, f)) / total_flow < 1e-5:
            return it
        step = 0.85
        for fi, ph, cap in zip(f, phi, caps):
            diff = ph - fi
            if fi + step * diff >= 0.995 * cap:
                step = min(step, 0.5 * (cap - fi) / max(diff, 1e-9))
        f = [fi + step * (ph - fi) for fi, ph in zip(f, phi)]
    return 500

def run_experiment_1():
    print("\n================================================================================")
    print("EXPERIMENT 1: Unified Phase Curve k_opt(p) = (2p+1)/(p+1) & 10^6x Scale Invariance")
    print("================================================================================")
    base_costs = [1.2, 2.5, 4.8, 9.1, 15.0, 22.4, 38.0, 64.0]
    ref_k = kirchhoff_equilibrium(base_costs, k=1.5)
    ref_s = softmax_temperature(base_costs, temp=1.0)

    print("\n[1A] Scale-Invariance Drift L1-Error across 6 Orders of Magnitude (alpha * c):")
    print(f"{'Scale alpha':<12} | {'Kirchhoff (k=1.5) Drift':<23} | {'Softmax (T=1.0) Drift':<21} | {'Softmax Regime'}")
    print("-" * 82)
    for alpha in [1e-3, 1e-2, 1.0, 1e2, 1e3]:
        scaled = [alpha * v for v in base_costs]
        pk = kirchhoff_equilibrium(scaled, k=1.5)
        ps = softmax_temperature(scaled, temp=1.0)
        dk = sum(abs(a - b) for a, b in zip(pk, ref_k))
        ds = sum(abs(a - b) for a, b in zip(ps, ref_s))
        regime = "Nominal" if 0.05 <= alpha <= 50 else ("Uniform Washout" if alpha < 0.05 else "Argmax Collapse")
        print(f"{alpha:<12.0e} | {dk:<23.2e} | {ds:<21.4f} | {regime}")

    print("\n[1B] Geodesic Curvature Matching: Iterations to RelGap < 1e-5 on Bridged DAG:")
    print(f"{'Barrier p':<10} | {'k_opt(p)':<10} | {'k=1.15':<7} {'k=1.35':<7} {'k=1.50':<7} {'k=1.67':<7} {'k=1.83':<7} {'k=2.00':<7} | {'Empirical Best'}")
    print("-" * 92)
    k_grid = [1.15, 1.35, 1.50, 1.67, 1.83, 2.00]
    for p_ord in [0.2, 1.0, 2.0, 5.0]:
        k_opt = (2.0 * p_ord + 1.0) / (p_ord + 1.0)
        row = [solve_barrier_dag(p_ord, kv) for kv in k_grid]
        best_k = k_grid[row.index(min(row))]
        print(f"{p_ord:<10.2f} | {k_opt:<10.2f} | {row[0]:<7d} {row[1]:<7d} {row[2]:<7d} {row[3]:<7d} {row[4]:<7d} {row[5]:<7d} | k = {best_k:.2f}")

# ============================================================================
# 3. EXPERIMENT 2: END-TO-END ALL-KIRCHHOFF STACK (DISTRIBUTED MOE + NETWORK)
# ============================================================================

def run_experiment_2():
    print("\n================================================================================")
    print("EXPERIMENT 2: End-to-End All-Kirchhoff Stack (Distributed MoE + Telemetry Network)")
    print("================================================================================")
    rng = random.Random(2026)
    num_tokens, num_experts, num_links = 1024, 16, 8
    total_ticks, crisis_tick = 200, 100

    lambda_exp = [1.0] * num_experts
    min_rtt = [10.0, 12.0, 11.0, 14.0, 15.0, 18.0, 20.0, 22.0]
    cap_links = [180.0, 180.0, 160.0, 160.0, 140.0, 140.0, 120.0, 120.0]
    smooth_rtt = list(min_rtt)

    sum_moe_max, sum_crisis_k, sum_crisis_sm, crisis_samples = 0.0, 0.0, 0.0, 0

    for tick in range(total_ticks):
        cur_cap = list(cap_links)
        if tick >= crisis_tick:
            cur_cap[0] *= 0.45
            cur_cap[1] *= 0.45

        exp_load = [0.0] * num_experts
        for _ in range(num_tokens):
            c_tok = []
            for e in range(num_experts):
                z = rng.gauss(0.0, 1.0) + (1.8 if e == 0 else 0.0)
                sp = z if z < -20 else (-z if -z > 20 else math.log1p(math.exp(-z)))
                c_tok.append(sp + 1e-3)
            p_exp = kirchhoff_equilibrium(c_tok, lambda_exp, k=2.0)
            for e in range(num_experts):
                exp_load[e] += p_exp[e]

        target_load = num_tokens / num_experts
        max_norm = max(el / target_load for el in exp_load)
        for e in range(num_experts):
            lambda_exp[e] *= (max(exp_load[e], 1e-3) / target_load) ** 0.75
        if tick >= 20:
            sum_moe_max += max_norm

        k_net = (5.0 / 3.0) if tick >= crisis_tick else 2.0
        marg_cost = []
        for i in range(num_links):
            q = max(0.0, smooth_rtt[i] - min_rtt[i])
            marg_cost.append(smooth_rtt[i] + (q * q) / min_rtt[i])
        p_net = kirchhoff_equilibrium(marg_cost, k=k_net)
        p_sm = softmax_temperature(marg_cost, temp=5.0)

        total_traffic = 520.0
        tick_k, tick_sm = 0.0, 0.0
        for i in range(num_links):
            fk, fsm = total_traffic * p_net[i], total_traffic * p_sm[i]
            noise = 1.0 + 0.15 * rng.gauss(0.0, 1.0)
            lat_k = min_rtt[i] * (1.0 + 2.0 * ((fk / cur_cap[i]) ** 2.0)) * noise
            lat_sm = min_rtt[i] * (1.0 + 2.0 * ((fsm / cur_cap[i]) ** 2.0)) * noise
            smooth_rtt[i] = 0.7 * smooth_rtt[i] + 0.3 * lat_k
            tick_k += p_net[i] * lat_k
            tick_sm += p_sm[i] * lat_sm
        if tick >= crisis_tick:
            sum_crisis_k += tick_k
            sum_crisis_sm += tick_sm
            crisis_samples += 1

    avg_max = sum_moe_max / (total_ticks - 20)
    avg_k = sum_crisis_k / crisis_samples
    avg_sm = sum_crisis_sm / crisis_samples
    print(f"MoE Peak Normalized Load (Ideal = 1.00x, Gate Bias +1.8):  {avg_max:.4f}x")
    print(f"Post-Gray-Failure Mean Latency (Boltzmann Softmax):        {avg_sm:.2f} ms")
    print(f"Post-Gray-Failure Mean Latency (All-Kirchhoff k=5/3):      {avg_k:.2f} ms (-{100.0*(avg_sm-avg_k)/avg_sm:.1f}%)")
# ============================================================================
# 4. NEURAL NETWORK MODULES FOR EXPERIMENTS 3 & 4
# ============================================================================

class GroundedGKA(nn.Module):
    def __init__(self, group_size=8, init_g0=0.45):
        super().__init__()
        self.group_size = group_size
        self.gamma = math.sqrt(group_size) * 1.6
        self.log_g0 = nn.Parameter(torch.tensor(math.log(init_g0), dtype=torch.float32))

    def forward(self, x):
        return GroundedGKAFn.apply(x, self.log_g0, self.group_size, self.gamma)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

def quantize_int4(tensor, bound):
    scale = bound / 7.0
    return torch.clamp(torch.round(tensor / scale), -7.0, 7.0) * scale

class DeepNetwork(nn.Module):
    def __init__(self, arch, in_dim=784, hidden_dim=128, out_dim=10, num_layers=12, group_sizes=None):
        super().__init__()
        self.arch = arch
        self.num_layers = num_layers
        self.group_sizes = group_sizes or [8] * num_layers
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()

        for l in range(num_layers):
            if l > 0:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            if arch == "ReLU+LN":
                self.norms.append(nn.LayerNorm(hidden_dim))
                self.acts.append(nn.ReLU())
            elif arch == "GELU+LN":
                self.norms.append(nn.LayerNorm(hidden_dim))
                self.acts.append(nn.GELU())
            elif arch == "SwiGLU+RMSNorm":
                self.norms.append(RMSNorm(hidden_dim))
                self.acts.append(nn.Linear(hidden_dim, hidden_dim))
            elif arch == "Grounded-GKA":
                self.norms.append(nn.Identity())
                self.acts.append(GroundedGKA(self.group_sizes[l]))

        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, int4_mode=False):
        clip_act = 10.0
        if "GKA" in self.arch:
            clip_act = math.sqrt(self.group_sizes[-1]) * 1.6
            B, D = x.shape
            xg = x.view(B, D // 8, 8)
            rms = torch.sqrt(torch.mean(xg * xg, dim=-1, keepdim=True) + 1e-6)
            x = (xg / rms).view(B, D)

        h = F.linear(x, quantize_int4(self.in_proj.weight, 0.5), self.in_proj.bias) if int4_mode else self.in_proj(x)
        for l in range(self.num_layers):
            prev = h
            if l > 0:
                lin = self.layers[l - 1]
                h = F.linear(h, quantize_int4(lin.weight, 0.35), lin.bias) if int4_mode else lin(h)
            if self.arch == "SwiGLU+RMSNorm":
                hn = self.norms[l](h)
                gate_lin = self.acts[l]
                g = F.linear(hn, quantize_int4(gate_lin.weight, 0.35), gate_lin.bias) if int4_mode else gate_lin(hn)
                h = F.silu(hn) * g
            else:
                h = self.acts[l](self.norms[l](h))
            if l > 0:
                h = 0.75 * prev + 0.25 * h
            if int4_mode:
                h = quantize_int4(h, clip_act)

        return F.linear(h, quantize_int4(self.head.weight, 0.5), self.head.bias) if int4_mode else self.head(h)

class StandardViT(nn.Module):
    """Standard Vision Transformer (Softmax Attention + GELU + LayerNorm) on 16 patches (7x7)."""
    def __init__(self, patch_dim=49, num_patches=16, d_model=128, n_heads=4, num_layers=6, out_dim=10):
        super().__init__()
        self.num_patches = num_patches
        self.patch_dim = patch_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "qkv": nn.Linear(d_model, 3 * d_model),
                "proj": nn.Linear(d_model, d_model),
                "ln2": nn.LayerNorm(d_model),
                "fc1": nn.Linear(d_model, 2 * d_model),
                "fc2": nn.Linear(2 * d_model, d_model),
            }) for _ in range(num_layers)
        ])
        self.head_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x, int4_mode=False):
        B = x.size(0)
        patches = x.view(B, self.num_patches, self.patch_dim)
        if int4_mode:
            h = F.linear(patches, quantize_int4(self.patch_embed.weight, 0.5), self.patch_embed.bias) + self.pos_embed
        else:
            h = self.patch_embed(patches) + self.pos_embed

        for blk in self.blocks:
            hn = blk["ln1"](h)
            qkv = F.linear(hn, quantize_int4(blk["qkv"].weight, 0.4), blk["qkv"].bias) if int4_mode else blk["qkv"](hn)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, self.num_patches, self.n_heads, self.d_head).transpose(1, 2)
            k = k.view(B, self.num_patches, self.n_heads, self.d_head).transpose(1, 2)
            v = v.view(B, self.num_patches, self.n_heads, self.d_head).transpose(1, 2)

            attn = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
            out = (attn @ v).transpose(1, 2).contiguous().view(B, self.num_patches, self.d_model)
            out = F.linear(out, quantize_int4(blk["proj"].weight, 0.4), blk["proj"].bias) if int4_mode else blk["proj"](out)
            h = h + out
            if int4_mode:
                h = quantize_int4(h, 10.0)

            hn2 = blk["ln2"](h)
            ff = F.linear(hn2, quantize_int4(blk["fc1"].weight, 0.4), blk["fc1"].bias) if int4_mode else blk["fc1"](hn2)
            ff = F.gelu(ff)
            ff = F.linear(ff, quantize_int4(blk["fc2"].weight, 0.4), blk["fc2"].bias) if int4_mode else blk["fc2"](ff)
            h = h + ff
            if int4_mode:
                h = quantize_int4(h, 10.0)

        pooled = self.head_ln(h.mean(dim=1))
        return F.linear(pooled, quantize_int4(self.head.weight, 0.5), self.head.bias) if int4_mode else self.head(pooled)
class RecursiveAllKirchhoffViT(nn.Module):
    """Self-Similar Recursive Vision Transformer:
    Single shared Kirchhoff Attention (k=1.5, no Softmax) + Grounded GKA (no GELU/LayerNorm)
    looped L=8 steps on 16 image patches (7x7)."""
    def __init__(self, patch_dim=49, num_patches=16, d_model=128, n_heads=4, steps=8, group_size=8, out_dim=10):
        super().__init__()
        self.num_patches = num_patches
        self.patch_dim = patch_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.steps = steps

        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.05)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_proj = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, 2 * d_model)
        self.ff2 = nn.Linear(2 * d_model, d_model)
        self.gka_attn = GroundedGKA(group_size=group_size)
        self.gka_ff1 = GroundedGKA(group_size=group_size)
        self.gka_ff2 = GroundedGKA(group_size=group_size)

        self.head = nn.Linear(d_model, out_dim)

    def kirchhoff_attention(self, state, int4_mode=False):
        B, T, D = state.shape
        qkv = F.linear(state, quantize_int4(self.qkv.weight, 0.4), self.qkv.bias) if int4_mode else self.qkv(state)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q_rms = torch.sqrt(torch.mean(q * q, dim=-1, keepdim=True) + 1e-6)
        k_rms = torch.sqrt(torch.mean(k * k, dim=-1, keepdim=True) + 1e-6)
        qn, kn = q / q_rms, k / k_rms

        sim = (qn @ kn.transpose(-2, -1)) / math.sqrt(self.d_head)
        c = F.softplus(-sim) + 1e-3
        cond = 1.0 / (c * c)
        p_attn = cond / torch.sum(cond, dim=-1, keepdim=True)

        out = (p_attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        out = F.linear(out, quantize_int4(self.attn_proj.weight, 0.4), self.attn_proj.bias) if int4_mode else self.attn_proj(out)
        return out

    def forward(self, x, int4_mode=False):
        B = x.size(0)
        xg = x.view(B, x.size(1) // 8, 8)
        rms = torch.sqrt(torch.mean(xg * xg, dim=-1, keepdim=True) + 1e-6)
        x = (xg / rms).view(B, -1)

        patches = x.view(B, self.num_patches, self.patch_dim)
        if int4_mode:
            state = F.linear(patches, quantize_int4(self.patch_embed.weight, 0.5), self.patch_embed.bias) + self.pos_embed
            state = self.gka_attn(state.view(B * self.num_patches, self.d_model)).view(B, self.num_patches, self.d_model)
            state = quantize_int4(state, self.gka_attn.gamma)
        else:
            state = self.patch_embed(patches) + self.pos_embed
            state = self.gka_attn(state.view(B * self.num_patches, self.d_model)).view(B, self.num_patches, self.d_model)

        for _ in range(self.steps):
            attn_out = self.kirchhoff_attention(state, int4_mode=int4_mode)
            state = 0.75 * state + 0.25 * attn_out
            if int4_mode:
                state = quantize_int4(state, 6.0)

            T = self.num_patches
            flat = state.view(B * T, self.d_model)
            h1 = F.linear(flat, quantize_int4(self.ff1.weight, 0.4), self.ff1.bias) if int4_mode else self.ff1(flat)
            h1 = self.gka_ff1(h1)
            h2 = F.linear(h1, quantize_int4(self.ff2.weight, 0.4), self.ff2.bias) if int4_mode else self.ff2(h1)
            h2 = self.gka_ff2(h2).view(B, T, self.d_model)

            state = 0.75 * state + 0.25 * h2
            if int4_mode:
                state = quantize_int4(state, self.gka_ff2.gamma)

        pooled = state.mean(dim=1)
        return F.linear(pooled, quantize_int4(self.head.weight, 0.5), self.head.bias) if int4_mode else self.head(pooled)

def make_datasets(n_train=12000, n_test=2000):
    from torchvision import datasets
    train_ds = datasets.FashionMNIST(root="./data", train=True, download=True)
    test_ds = datasets.FashionMNIST(root="./data", train=False, download=True)

    x_tr = (train_ds.data[:n_train].float().view(n_train, 784) / 255.0 - 0.2860) / 0.3530
    y_tr = train_ds.targets[:n_train].long()
    x_te = (test_ds.data[:n_test].float().view(n_test, 784) / 255.0 - 0.2860) / 0.3530
    y_te = test_ds.targets[:n_test].long()
    return (x_tr.to(device), y_tr.to(device)), (x_te.to(device), y_te.to(device))

def train_model(model, x_tr, y_tr, epochs=18, lr=2.5e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    batch_size = 128
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(x_tr.size(0), device=device)
        for i in range(0, x_tr.size(0), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

@torch.no_grad()
def evaluate_model(model, x_te, y_te):
    model.eval()
    clean = (model(x_te).argmax(dim=-1) == y_te).float().mean().item() * 100.0

    g = torch.Generator().manual_seed(999)
    x_spike = x_te.clone()
    spike_idx = torch.randint(0, x_te.size(1), (x_te.size(0), 4), generator=g)
    for r in range(x_te.size(0)):
        x_spike[r, spike_idx[r, 0]] += 12.0
        x_spike[r, spike_idx[r, 1]] -= 12.0
        x_spike[r, spike_idx[r, 2]] += 12.0
        x_spike[r, spike_idx[r, 3]] -= 12.0
    spike = (model(x_spike).argmax(dim=-1) == y_te).float().mean().item() * 100.0

    scale10 = (model(x_te * 10.0).argmax(dim=-1) == y_te).float().mean().item() * 100.0
    int4 = (model(x_te, int4_mode=True).argmax(dim=-1) == y_te).float().mean().item() * 100.0
    return clean, spike, scale10, int4

def run_experiments_3_and_4():
    (x_tr, y_tr), (x_te, y_te) = make_datasets(12000, 2000)

    print("\n================================================================================")
    print("EXPERIMENT 3: Fashion-MNIST (12 Layers) — Grounded GKA (Layer-Wise N_l) vs Baselines")
    print("================================================================================")
    print(f"{'Architecture (12 Layers)':<34} | {'Clean Acc':>9} | {'±12σ Spike':>10} | {'10x Scale':>9} | {'INT4 PTQ':>9}")
    print("-" * 82)

    pyramid_n = [16, 16, 16, 16, 8, 8, 8, 8, 4, 4, 4, 4]
    fixed_n = [8] * 12
    configs = [
        ("ReLU + LayerNorm", "ReLU+LN", fixed_n),
        ("GELU + LayerNorm", "GELU+LN", fixed_n),
        ("SwiGLU + RMSNorm", "SwiGLU+RMSNorm", fixed_n),
        ("Grounded GKA (Fixed N=8, No LN)", "Grounded-GKA", fixed_n),
        ("Grounded GKA (Pyramid 16->8->4)", "Grounded-GKA", pyramid_n),
    ]
    for name, arch, gs in configs:
        torch.manual_seed(77)
        m = DeepNetwork(arch, 784, 128, 10, 12, gs).to(device)
        train_model(m, x_tr, y_tr, epochs=18, lr=2.5e-3)
        clean, spike, scale10, int4 = evaluate_model(m, x_te, y_te)
        print(f"{name:<34} | {clean:8.2f}% | {spike:9.2f}% | {scale10:8.2f}% | {int4:8.2f}%")

    print("\n================================================================================")
    print("EXPERIMENT 4: Fashion-MNIST (16 Patches) — Recursive All-Kirchhoff ViT vs Standard ViT")
    print("================================================================================")
    print(f"{'Architecture':<42} | {'Params':>8} | {'Blocks':>6} | {'Unrolled':>8} | {'Clean Acc':>9} | {'±12σ Spike':>10} | {'INT4 PTQ':>9}")
    print("-" * 108)

    torch.manual_seed(77)
    m_vit_1 = StandardViT(49, 16, 128, 4, num_layers=1, out_dim=10).to(device)
    train_model(m_vit_1, x_tr, y_tr, epochs=18, lr=2.5e-3)
    c_v1, sp_v1, _, i4_v1 = evaluate_model(m_vit_1, x_te, y_te)
    print(f"{'Standard ViT (1 Block, Iso-Parameter)':<42} | {sum(p.numel() for p in m_vit_1.parameters()):8d} | {1:6d} | {1:8d} | {c_v1:8.2f}% | {sp_v1:9.2f}% | {i4_v1:8.2f}%")

    torch.manual_seed(77)
    m_vit_8 = StandardViT(49, 16, 128, 4, num_layers=8, out_dim=10).to(device)
    train_model(m_vit_8, x_tr, y_tr, epochs=18, lr=2.0e-3)
    c_v8, sp_v8, _, i4_v8 = evaluate_model(m_vit_8, x_te, y_te)
    print(f"{'Standard ViT (8 Blocks, 7.55x Params)':<42} | {sum(p.numel() for p in m_vit_8.parameters()):8d} | {8:6d} | {8:8d} | {c_v8:8.2f}% | {sp_v8:9.2f}% | {i4_v8:8.2f}%")

    torch.manual_seed(77)
    m_rec_vit = RecursiveAllKirchhoffViT(49, 16, 128, 4, steps=8, group_size=8, out_dim=10).to(device)
    train_model(m_rec_vit, x_tr, y_tr, epochs=18, lr=2.5e-3)
    c_rv, sp_rv, _, i4_rv = evaluate_model(m_rec_vit, x_te, y_te)
    print(f"{'Recursive All-Kirchhoff ViT (L=8, No LN)':<42} | {sum(p.numel() for p in m_rec_vit.parameters()):8d} | {1:6d} | {8:8d} | {c_rv:8.2f}% | {sp_rv:9.2f}% | {i4_rv:8.2f}%")

def main():
    t0 = time.time()
    print("================================================================================")
    print("KIRCHHOFF NETWORKS: UNIFIED VARIATIONAL BENCHMARK SUITE (PYTHON / PYTORCH)")
    print("================================================================================")
    verify_all_theorems()
    run_experiment_1()
    run_experiment_2()
    run_experiments_3_and_4()
    print(f"\nAll 4 unified experiments completed in {time.time() - t0:.2f}s on {device}.")

if __name__ == "__main__":
    main()
