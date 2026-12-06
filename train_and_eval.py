"""Train and evaluate MS-DiT and 3 ablation models on STL-10 (64x64) via Rectified Flow Matching."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ms_dit_gen.data import (
    NUM_CLASSES,
    STL10_CLASSES,
    STL10MultiSourceDataset,
    load_stl10_splits,
)
from ms_dit_gen.metrics import (
    EvalFeatureNet,
    compute_edge_and_color_metrics,
    compute_psnr,
    compute_ssim,
    frechet_distance,
)
from ms_dit_gen.model import MSDiT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def sample_rectified_flow(
    model: MSDiT,
    y: torch.Tensor,
    edge_map: torch.Tensor,
    color_map: torch.Tensor,
    steps: int = 40,
    cfg_scale: float = 2.0,
    seed: int = 42,
    record_trajectory: bool = False,
) -> Tuple[torch.Tensor, Dict]:
    """Midpoint (RK2) ODE integration for Rectified Flow from t=0 (noise) to t=1 (image)."""
    model.eval()
    device = y.device
    B = y.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((B, 3, model.img_size, model.img_size), generator=g, device=device)

    dt = 1.0 / steps
    null_y = torch.full_like(y, model.null_class_id)
    traj = []
    gate_curve = []
    mid_feats = None

    def predict_v(x_cur: torch.Tensor, t_val: float, want_extras: bool = False):
        t_tensor = torch.full((B,), t_val, device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if cfg_scale > 1.0 and model.mode == "sem_only":
                v_cond = model(x_cur, t_tensor, y, edge_map, color_map, return_extras=False)
                v_uncond = model(x_cur, t_tensor, null_y, edge_map, color_map, return_extras=False)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
                extras = {}
            else:
                if want_extras:
                    v, extras = model(x_cur, t_tensor, y, edge_map, color_map, return_extras=True)
                else:
                    v = model(x_cur, t_tensor, y, edge_map, color_map, return_extras=False)
                    extras = {}
        return v.float(), extras

    snapshot_steps = {0, steps // 5, (2 * steps) // 5, (3 * steps) // 5, (4 * steps) // 5, steps}
    if record_trajectory:
        traj.append((0.0, x.clamp(-1, 1).cpu()))

    for step in range(steps):
        t0 = step * dt
        t_mid = (step + 0.5) * dt
        want_ex = record_trajectory or (step == int(steps * 0.75))

        v1, extras = predict_v(x, t0, want_extras=want_ex)
        if want_ex and "gate_weights" in extras:
            # Record mean gate weights across spatial tokens: (B, 2)
            gate_curve.append((t0, extras["gate_weights"].float().mean(dim=1).cpu().numpy()))
        if step == int(steps * 0.75) and "mid_features" in extras:
            mid_feats = extras["mid_features"].float().cpu().numpy()

        x_mid = x + 0.5 * dt * v1
        v2, _ = predict_v(x_mid, t_mid, want_extras=False)
        x = x + dt * v2

        if record_trajectory and (step + 1) in snapshot_steps:
            traj.append(((step + 1) * dt, x.clamp(-1, 1).cpu()))

    info = {"trajectory": traj, "gate_curve": gate_curve, "mid_features": mid_feats}
    return x.clamp(-1.0, 1.0), info


def train_eval_feature_net(
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    epochs: int = 20,
) -> EvalFeatureNet:
    ckpt_path = out_dir / "eval_feature_net.pt"
    net = EvalFeatureNet(num_classes=NUM_CLASSES, feat_dim=256).to(device)
    if ckpt_path.exists():
        net.load_state_dict(torch.load(ckpt_path, map_location=device))
        net.eval()
        return net

    print("\n[Evaluator] Training independent STL-10 CNN feature extractor for FFD & CAS metrics...")
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        net.train()
        for imgs, _, _, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, _ = net(imgs)
                loss = criterion(logits, labels)
            loss.backward()
            opt.step()
        sched.step()

    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, _, _, labels in test_loader:
            logits, _ = net(imgs.to(device))
            correct += (logits.argmax(dim=-1).cpu() == labels).sum().item()
            total += labels.size(0)
    print(f"[Evaluator] Independent STL-10 Real Test Accuracy: {correct / total * 100:.2f}%")
    torch.save(net.state_dict(), ckpt_path)
    return net


@torch.no_grad()
def evaluate_generator(
    model: MSDiT,
    eval_net: EvalFeatureNet,
    eval_loader: DataLoader,
    device: torch.device,
    sample_steps: int = 40,
    seed: int = 42,
) -> Dict:
    model.eval()
    eval_net.eval()

    psnr_list, ssim_list, edge_list, color_list = [], [], [], []
    real_feats, gen_feats = [], []
    gen_correct, total = 0, 0
    dit_mid_feats = []
    all_labels = []
    saved_real, saved_gen, saved_edge, saved_color = [], [], [], []

    for batch_idx, (imgs, edge_map, color_map, labels) in enumerate(eval_loader):
        imgs = imgs.to(device, non_blocking=True)
        edge_map = edge_map.to(device, non_blocking=True)
        color_map = color_map.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        gen_imgs, info = sample_rectified_flow(
            model, labels, edge_map, color_map,
            steps=sample_steps,
            cfg_scale=2.0 if model.mode == "sem_only" else 1.0,
            seed=seed + batch_idx,
            record_trajectory=False,
        )

        bs = imgs.size(0)
        psnr_list.append(compute_psnr(gen_imgs, imgs) * bs)
        ssim_list.append(compute_ssim(gen_imgs, imgs) * bs)
        ec, cm = compute_edge_and_color_metrics(gen_imgs, imgs)
        edge_list.append(ec * bs)
        color_list.append(cm * bs)

        _, f_real = eval_net(imgs)
        logits_gen, f_gen = eval_net(gen_imgs)
        real_feats.append(f_real.cpu().numpy())
        gen_feats.append(f_gen.cpu().numpy())
        gen_correct += (logits_gen.argmax(dim=-1) == labels).sum().item()
        total += bs

        if info["mid_features"] is not None:
            dit_mid_feats.append(info["mid_features"])
        all_labels.append(labels.cpu().numpy())

        if batch_idx == 0:
            saved_real.append(imgs[:40].cpu().numpy())
            saved_gen.append(gen_imgs[:40].cpu().numpy())
            saved_edge.append(edge_map[:40].cpu().numpy())
            saved_color.append(color_map[:40].cpu().numpy())

    real_feats_np = np.concatenate(real_feats, axis=0)
    gen_feats_np = np.concatenate(gen_feats, axis=0)
    ffd = frechet_distance(real_feats_np, gen_feats_np)

    metrics = {
        "psnr_db": round(sum(psnr_list) / total, 4),
        "ssim": round(sum(ssim_list) / total, 4),
        "edge_consistency": round(sum(edge_list) / total, 4),
        "color_mae": round(sum(color_list) / total, 4),
        "ffd": round(ffd, 4),
        "cas_acc": round(gen_correct / total * 100.0, 2),
    }

    artifacts = {
        "real_imgs": np.concatenate(saved_real, axis=0),
        "gen_imgs": np.concatenate(saved_gen, axis=0),
        "edge_maps": np.concatenate(saved_edge, axis=0),
        "color_maps": np.concatenate(saved_color, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "eval_gen_feats": gen_feats_np,
        "eval_real_feats": real_feats_np,
    }
    if dit_mid_feats:
        artifacts["dit_mid_feats"] = np.concatenate(dit_mid_feats, axis=0)
    return {"metrics": metrics, "artifacts": artifacts}


def train_single_mode(
    mode: str,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    eval_net: EvalFeatureNet,
    epochs: int,
    lr: float,
    sample_steps: int,
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> Dict:
    set_seed(seed)
    mode_dir = out_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)

    model = MSDiT(
        img_size=64,
        patch_size=4,
        in_channels=3,
        hidden_size=256,
        depth=6,
        num_heads=8,
        mlp_ratio=4.0,
        num_classes=NUM_CLASSES,
        mode=mode,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = count_params(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {"train_loss": []}
    t_start = time.time()

    print(f"\n{'='*72}")
    print(f"[{mode.upper()}] Training started | Params: {n_params:,} | Epochs: {epochs} | Device: {device}")
    print(f"{'='*72}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for imgs, edge_map, color_map, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            edge_map = edge_map.to(device, non_blocking=True)
            color_map = color_map.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            B = imgs.size(0)
            # Classifier-free guidance label dropout (10%)
            drop_mask = torch.rand(B, device=device) < 0.10
            labels_in = torch.where(drop_mask, torch.full_like(labels, model.null_class_id), labels)

            # Rectified Flow Matching: x_t = (1 - t) * noise + t * x_1, target v = x_1 - noise
            t = torch.rand(B, device=device)
            noise = torch.randn_like(imgs)
            t_view = t.view(B, 1, 1, 1)
            x_t = (1.0 - t_view) * noise + t_view * imgs
            v_target = imgs - noise

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_pred = model(x_t, t, labels_in, edge_map, color_map, return_extras=False)
                loss = F.mse_loss(v_pred, v_target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            update_ema(ema_model, model, decay=0.995)

            running_loss += loss.item() * B
            n_seen += B

        scheduler.step()
        ep_loss = running_loss / max(n_seen, 1)
        history["train_loss"].append(ep_loss)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | Flow Matching MSE Loss: {ep_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    elapsed = time.time() - t_start
    torch.save(ema_model.state_dict(), mode_dir / "ema_model.pt")
    with open(mode_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"[{mode.upper()}] Training finished in {elapsed:.1f}s. Evaluating on held-out STL-10 test set...")
    eval_out = evaluate_generator(ema_model, eval_net, eval_loader, device, sample_steps=sample_steps, seed=seed)
    metrics = eval_out["metrics"]
    metrics["num_params"] = n_params
    metrics["train_time_sec"] = round(elapsed, 2)
    metrics["final_train_loss"] = round(history["train_loss"][-1], 4)

    with open(mode_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    np.savez_compressed(mode_dir / "eval_outputs.npz", **eval_out["artifacts"])

    print(
        f"-> [{mode.upper()}] PSNR={metrics['psnr_db']:.2f} dB | SSIM={metrics['ssim']:.4f} | "
        f"Edge-r={metrics['edge_consistency']:.4f} | Color-MAE={metrics['color_mae']:.4f} | "
        f"FFD={metrics['ffd']:.2f} | CAS={metrics['cas_acc']:.2f}%"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MS-DiT on STL-10 (64x64)")
    parser.add_argument("--data-dir", type=str, default="/home/temp/xiangsi/ms_dit_gen/data")
    parser.add_argument("--output-dir", type=str, default="/home/temp/xiangsi/ms_dit_gen/outputs")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sample-steps", type=int, default=40)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["sem_only", "sem_edge", "concat", "ms_dit"],
        choices=["sem_only", "sem_edge", "concat", "ms_dit"],
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading STL-10 (64x64) from {args.data_dir}...")
    tr_x, tr_y, te_x, te_y = load_stl10_splits(args.data_dir, img_size=64, test_per_class=300, seed=args.seed)
    print(f"Split ready: Train={len(tr_x)}, Test={len(te_x)}, Shape={tr_x.shape}")

    # Stratified evaluation subset of test set (e.g. 100 per class = 1,000 images)
    per_cls = args.eval_samples // NUM_CLASSES
    eval_idx = []
    for c in range(NUM_CLASSES):
        idx_c = np.where(te_y == c)[0][:per_cls]
        eval_idx.append(idx_c)
    eval_idx = np.concatenate(eval_idx)
    # Interleave classes so first 40 images contain all 10 classes nicely
    eval_idx = eval_idx.reshape(NUM_CLASSES, per_cls).T.reshape(-1)

    train_ds = STL10MultiSourceDataset(tr_x, tr_y, augment=True)
    test_full_ds = STL10MultiSourceDataset(te_x, te_y, augment=False)
    eval_ds = STL10MultiSourceDataset(te_x[eval_idx], te_y[eval_idx], augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    test_full_loader = DataLoader(test_full_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=100, shuffle=False, num_workers=2, pin_memory=True)

    eval_net = train_eval_feature_net(train_loader, test_full_loader, device, out_dir, epochs=20)

    summary = {
        "config": vars(args),
        "classes": list(STL10_CLASSES),
        "train_size": len(tr_x),
        "test_size": len(te_x),
        "eval_subset_size": len(eval_ds),
        "results": {},
    }

    for mode in args.modes:
        metrics = train_single_mode(
            mode=mode,
            train_loader=train_loader,
            eval_loader=eval_loader,
            eval_net=eval_net,
            epochs=args.epochs,
            lr=args.lr,
            sample_steps=args.sample_steps,
            seed=args.seed,
            device=device,
            out_dir=out_dir,
        )
        summary["results"][mode] = metrics

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 92)
    print("FINAL MULTI-SOURCE IMAGE GENERATION ABLATION SUMMARY (STL-10 64×64, N=1,000 Held-Out Test)")
    print("=" * 92)
    print(f"{'Model':<12} {'Params':>10} {'PSNR(dB)↑':>10} {'SSIM↑':>8} {'Edge-r↑':>9} {'ColorMAE↓':>10} {'FFD↓':>8} {'CAS(%)↑':>9}")
    print("-" * 92)
    for mode in args.modes:
        m = summary["results"][mode]
        print(
            f"{mode:<12} {m['num_params']:>10,} {m['psnr_db']:>10.2f} {m['ssim']:>8.4f} "
            f"{m['edge_consistency']:>9.4f} {m['color_mae']:>10.4f} {m['ffd']:>8.2f} {m['cas_acc']:>9.2f}"
        )


if __name__ == "__main__":
    main()
