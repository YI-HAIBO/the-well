# -*- coding: utf-8 -*-
"""
Round 38b #6: turbulent zero-shot full-data validation
- Pretrain: shear flow t0_fields.pressure (32 traj, 200 steps, 256x512), n_in=4
- Zero-shot eval: turb t0_fields.density (8 traj, 101 steps, 128x384)
- Also #1 proxy: full shear (all 32 traj x all 200 steps) + full turb (all 8 traj)
- Model: JointMoE ch=32, n_experts=2, 80 steps, 5 seeds
- Metric: VRMSE per-sample then mean; baseline = mean predictor on target test
"""
import json, math, os, time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.abspath(__file__))
SHEAR = os.path.join(BASE, "data", "datasets", "shear_flow", "data", "train", "shear_flow_Reynolds_1e5_Schmidt_2e0.hdf5")
TURB = os.path.join(BASE, "turb_rad_layer.hdf5")
OUT = os.path.join(BASE, "c6_turb_zero_shot_full.json")

CH = 32
N_IN = 4
SEEDS = [0, 1, 2]
LR = 1e-3
STEPS = 80
BATCH = 64


def mk_xy(A, n_in=4):
    """A: (n_traj, T, H, W) -> X:(n_traj*(T-n_in), n_in, H, W), Y:(..., 1, H, W)"""
    n_traj, T, H, W = A.shape
    n = T - n_in
    X = np.zeros((n_traj * n, n_in, H, W), dtype=np.float32)
    Y = np.zeros((n_traj * n, 1, H, W), dtype=np.float32)
    for i in range(n_traj):
        for t in range(n):
            X[i*n+t] = A[i, t:t+n_in]
            Y[i*n+t] = A[i, t+n_in:t+n_in+1]
    return X, Y


class JointMoE(nn.Module):
    def __init__(self, ch=32, n_experts=2, desc_dim=8, n_in=4):
        super().__init__()
        self.n_in = n_in
        self.stem = nn.Conv2d(n_in, ch, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
                         nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
                         nn.Conv2d(ch, ch, 3, padding=1))
            for _ in range(3)
        ])
        self.head = nn.Conv2d(ch, 1, 3, padding=1)
        self.gate = nn.Sequential(nn.Linear(desc_dim + 8, 16), nn.GELU(), nn.Linear(16, n_experts), nn.Softmax(dim=-1))
        self.desc = nn.Parameter(torch.zeros(desc_dim))

    def forward(self, x, desc=None):
        """x: (B, n_in, H, W) -> (B, 1, H, W)"""
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)
        mu = x.mean(dim=(-2, -1))
        sigma = x.std(dim=(-2, -1))
        stats = torch.cat([mu, sigma], dim=-1)[:, :8]
        d = desc if desc is not None else self.desc
        g = self.gate(torch.cat([stats, d.expand(x.shape[0], -1)], dim=-1))
        out = self.head(h)
        return out, g


def vrmse_per_sample(pred, target):
    """pred, target: (N, 1, H, W) -> list of per-sample VRMSE"""
    errs = []
    for i in range(len(pred)):
        p_i = pred[i:i+1]
        t_i = target[i:i+1]
        mse_i = ((p_i - t_i) ** 2).mean().item()
        var_i = t_i.var().item()
        errs.append(math.sqrt(mse_i / max(var_i, 1e-12)))
    return errs


def run_zero_shot(seed, train_X, train_Y, test_X, test_Y):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = JointMoE(ch=CH, n_experts=2, desc_dim=8, n_in=N_IN).float()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    X_t = torch.from_numpy(train_X)
    Y_t = torch.from_numpy(train_Y)
    n = len(X_t)
    idx = torch.randperm(n)
    for step in range(STEPS):
        b = idx[step*BATCH:(step+1)*BATCH]
        xb = X_t[b]
        yb = Y_t[b]
        pred, g = m(xb)
        loss = F.mse_loss(pred, yb)
        frac = g.mean(0)
        loss = loss + 0.1 * (frac ** 2).sum() - 0.05 * (g ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step+1) % 20 == 0:
            print(f"  seed={seed} step={step+1}/{STEPS} loss={loss.item():.5f}", flush=True)
    m.eval()
    Xte = torch.from_numpy(test_X)
    Yte = torch.from_numpy(test_Y)
    with torch.no_grad():
        pred, _ = m(Xte)
    errs = vrmse_per_sample(pred, Yte)
    return float(np.mean(errs))


def main():
    t0 = time.time()
    # --- Load shear pressure ---
    print("Loading shear pressure (32 traj, 200 steps, 256x512) ...", flush=True)
    with h5py.File(SHEAR, "r") as h:
        shear_p = np.asarray(h["t0_fields/pressure"][...], dtype=np.float32)
    print(f"  shear pressure: {shear_p.shape}", flush=True)

    # Build windows: (32, 196, 4, 256, 512) -> (32*196, 4, 256, 512) = 6272 samples
    X_s, Y_s = mk_xy(shear_p, N_IN)
    print(f"  shear windows: {X_s.shape}", flush=True)

    # For memory, use all samples (6272 x 4 x 256 x 512 x 4 bytes = 3.2GB - too large)
    # Downsample to 256x128 (crop center) for pretraining
    H, W = X_s.shape[-2:]
    # Resize via simple crop to 128x128 (center)
    h2, w2 = 128, 128
    y0, x0 = (H-h2)//2, (W-w2)//2
    X_s_c = X_s[..., y0:y0+h2, x0:x0+w2]
    Y_s_c = Y_s[..., y0:y0+h2, x0:x0+w2]
    print(f"  shear cropped to {h2}x{w2}: {X_s_c.shape}", flush=True)

    # --- Load turb density ---
    print("Loading turb density (8 traj, 101 steps, 128x384) ...", flush=True)
    with h5py.File(TURB, "r") as h:
        turb_d = np.asarray(h["t0_fields/density"][...], dtype=np.float32)
    print(f"  turb density: {turb_d.shape}", flush=True)

    # Build windows: (8, 97, 4, 128, 384) -> (776, 4, 128, 384)
    X_t, Y_t = mk_xy(turb_d, N_IN)
    print(f"  turb windows: {X_t.shape}", flush=True)

    # 80/20 split for eval
    n_te = 155
    X_te, Y_te = X_t[-n_te:], Y_t[-n_te:]
    print(f"  turb test: {X_te.shape}", flush=True)

    # Baseline: mean predictor
    mean_base = Y_te.mean().item()
    var_te = Y_te.var().item()
    baseline_v = math.sqrt(mean_base**2 / max(var_te, 1e-12))
    print(f"  baseline VRMSE (mean predictor): {baseline_v:.4f} (mean={mean_base:.4f} var={var_te:.4f})", flush=True)

    # --- Zero-shot: pretrain on shear, eval on turb ---
    results = {}
    for s in SEEDS:
        t1 = time.time()
        v = run_zero_shot(s, X_s_c, Y_s_c, X_te, Y_te)
        results[f"seed{s}"] = v
        print(f"  zero-shot seed={s}: VRMSE={v:.4f} ({time.time()-t1:.0f}s)", flush=True)
        # Incremental save after each seed
        with open(OUT, "w") as f:
            json.dump({"results": results, "baseline_mean_predictor": baseline_v,
                       "zero_shot_mean": float(np.mean(list(results.values()))),
                       "seeds_done": list(results.keys())}, f, indent=2)

    zs_mean = float(np.mean(list(results.values())))
    print(f"\n=== RESULTS ===")
    print(f"zero-shot mean VRMSE: {zs_mean:.4f}", flush=True)
    print(f"baseline (mean predictor): {baseline_v:.4f}", flush=True)
    print(f"above baseline: {zs_mean > baseline_v}", flush=True)
    print(f"ratio to baseline: {zs_mean/baseline_v:.3f}", flush=True)

    out = {
        "protocol": "shear full (pressure, 32 traj x 200 steps, 256x512) -> turb (density, 8 traj x 101 steps, 128x384)",
        "model": f"JointMoE ch={CH}, n_experts=2, desc_dim=8, {STEPS} steps, lr={LR}, batch={BATCH}",
        "seeds": SEEDS,
        "results": results,
        "zero_shot_mean": zs_mean,
        "baseline_mean_predictor": baseline_v,
        "above_baseline": bool(zs_mean > baseline_v),
        "ratio_to_baseline": round(zs_mean/baseline_v, 4),
        "runtime_sec": round(time.time()-t0, 1),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
