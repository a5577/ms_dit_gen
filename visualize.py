"""Generate publication-quality visualizations for MS-DiT on STL-10 (64x64).

Produces 6 figures demonstrating multi-source fusion & module effectiveness:
  1. fig1_generation_gallery.png     : Visual comparison of GT, Edge, Color, and all 4 models
  2. fig2_ablation_and_curves.png    : Training loss curves + 6 quantitative metrics bar charts
  3. fig3_cross_attention_maps.png   : Spatial Self-Attention vs. Edge & Color Cross-Attention maps
  4. fig4_adaptive_gate_dynamics.png : Adaptive Gate weights across timesteps t in [0,1] + spatial heatmaps
  5. fig5_trajectory_and_tsne.png    : Flow Matching denoising trajectory + t-SNE feature clustering
  6. fig6_disentangled_control.png   : Controlled editing (fixed structure + swapped color palette / class)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_score

from ms_dit_gen.data import (
    NUM_CLASSES,
    STL10_CLASSES,
    STL10MultiSourceDataset,
    extract_multi_source_conditions,
    load_stl10_splits,
)
from ms_dit_gen.model import MSDiT
from ms_dit_gen.train_and_eval import sample_rectified_flow

MODE_LABELS = {
    "sem_only": "DiT-Semantic",
    "sem_edge": "DiT-Sem+Edge",
    "concat": "DiT-Concat",
    "ms_dit": "MS-DiT (Proposed)",
}

MODE_COLORS = {
    "sem_only": "#94a3b8",
    "sem_edge": "#3b82f6",
    "concat": "#f59e0b",
    "ms_dit": "#dc2626",
}

CLASS_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


def to_rgb01(img_chw: np.ndarray) -> np.ndarray:
    return np.clip((img_chw.transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)


def plot_fig1_gallery(out_dir: Path, fig_dir: Path) -> None:
    modes = ["sem_only", "sem_edge", "concat", "ms_dit"]
    data_by_mode = {m: np.load(out_dir / m / "eval_outputs.npz") for m in modes}

    # Pick 8 diverse test images across different STL-10 classes (first 40 are interleaved by class)
    indices = [0, 1, 2, 3, 5, 6, 8, 9]
    row_titles = [
        "Ground Truth\n(Real STL-10)",
        "Source 2:\nStructural Edge",
        "Source 3:\nColor Layout",
        "DiT-Semantic\n(Single-Source)",
        "DiT-Sem+Edge\n(Dual-Source)",
        "DiT-Concat\n(Naive Fusion)",
        "MS-DiT\n(Proposed)",
    ]

    fig, axes = plt.subplots(len(row_titles), len(indices), figsize=(14.5, 11.5), gridspec_kw={"wspace": 0.06, "hspace": 0.08})
    ref = data_by_mode["ms_dit"]
    labels = ref["labels"]

    for col, idx in enumerate(indices):
        gt_img = to_rgb01(ref["real_imgs"][idx])
        edge_img = np.clip((ref["edge_maps"][idx, 0] + 1.0) * 0.5, 0.0, 1.0)
        color_img = to_rgb01(ref["color_maps"][idx])

        axes[0, col].imshow(gt_img)
        axes[0, col].set_title(f"{STL10_CLASSES[labels[idx]].capitalize()}", fontsize=10, fontweight="bold")
        axes[1, col].imshow(edge_img, cmap="gray")
        axes[2, col].imshow(color_img)

        for m_i, mode in enumerate(modes):
            gen_img = to_rgb01(data_by_mode[mode]["gen_imgs"][idx])
            axes[3 + m_i, col].imshow(gen_img)

        for r in range(len(row_titles)):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            if col == 0:
                axes[r, col].set_ylabel(row_titles[r], fontsize=9.2, fontweight="bold", rotation=0, labelpad=48, va="center")

    fig.suptitle(
        "Qualitative Multi-Source Controllable Image Generation Comparison on STL-10 (64×64)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(fig_dir / "fig1_generation_gallery.png")
    plt.close(fig)


def plot_fig2_ablation(out_dir: Path, summary: Dict, fig_dir: Path) -> None:
    modes = ["sem_only", "sem_edge", "concat", "ms_dit"]
    fig = plt.figure(figsize=(15.0, 8.2))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)

    # (a) Flow Matching Training Loss Curves
    ax0 = fig.add_subplot(gs[0, 0])
    for mode in modes:
        with open(out_dir / mode / "history.json", "r", encoding="utf-8") as f:
            hist = json.load(f)
        eps = np.arange(1, len(hist["train_loss"]) + 1)
        ax0.plot(eps, hist["train_loss"], label=MODE_LABELS[mode], color=MODE_COLORS[mode], lw=2.2 if mode == "ms_dit" else 1.6)
    ax0.set_title("(a) Flow Matching Training Loss")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Velocity MSE Loss (↓)")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8, frameon=True)

    metric_specs = [
        ("psnr_db", "(b) PSNR (dB) ↑", "PSNR (dB)", gs[0, 1]),
        ("ssim", "(c) Structural Similarity (SSIM) ↑", "SSIM", gs[0, 2]),
        ("edge_consistency", "(d) Edge Consistency (Pearson r) ↑", "Correlation r", gs[1, 0]),
        ("color_mae", "(e) Color Layout MAE ↓", "L1 Error", gs[1, 1]),
        ("ffd", "(f) Fréchet Feature Distance (FFD) ↓", "FFD", gs[1, 2]),
    ]

    x = np.arange(len(modes))
    short_names = ["Sem\nOnly", "Sem+\nEdge", "Concat\nFusion", "MS-DiT\n(Ours)"]

    for key, title, ylabel, slot in metric_specs:
        ax = fig.add_subplot(slot)
        vals = [summary["results"][m][key] for m in modes]
        colors = [MODE_COLORS[m] for m in modes]
        bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="white")
        for b, v, m in zip(bars, vals, modes):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + max(vals) * 0.02,
                f"{v:.3f}" if key in ("ssim", "edge_consistency", "color_mae") else f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if m == "ms_dit" else "normal",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.5)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Quantitative Ablation Study on STL-10 Held-Out Test Set (N = 1,000)", fontsize=13, fontweight="bold", y=0.99)
    fig.savefig(fig_dir / "fig2_ablation_and_curves.png")
    plt.close(fig)


@torch.no_grad()
def plot_fig3_and_fig4_attention_and_gates(
    te_x: np.ndarray,
    te_y: np.ndarray,
    out_dir: Path,
    fig_dir: Path,
    device: torch.device,
) -> Dict:
    model = MSDiT(
        img_size=64, patch_size=4, in_channels=3, hidden_size=256,
        depth=6, num_heads=8, mlp_ratio=4.0, num_classes=NUM_CLASSES, mode="ms_dit",
    ).to(device)
    model.load_state_dict(torch.load(out_dir / "ms_dit" / "ema_model.pt", map_location=device))
    model.eval()

    # Select 5 diverse classes: airplane(0), car(2), cat(3), horse(6), ship(8)
    chosen_classes = [0, 2, 3, 6, 8]
    sample_imgs, sample_edges, sample_colors, sample_labels = [], [], [], []
    for c in chosen_classes:
        idx = np.where(te_y == c)[0][1]
        img = torch.from_numpy(te_x[idx].copy()).float() / 127.5 - 1.0
        edge, color = extract_multi_source_conditions(img)
        sample_imgs.append(img)
        sample_edges.append(edge)
        sample_colors.append(color)
        sample_labels.append(c)

    imgs_t = torch.stack(sample_imgs).to(device)
    edges_t = torch.stack(sample_edges).to(device)
    colors_t = torch.stack(sample_colors).to(device)
    labels_t = torch.tensor(sample_labels, dtype=torch.long, device=device)

    # Probe attention & spatial gate maps at mid-late denoising step t = 0.70
    g = torch.Generator(device=device).manual_seed(123)
    noise = torch.randn_like(imgs_t)
    t_probe = torch.full((len(chosen_classes),), 0.70, device=device)
    x_t = 0.30 * noise + 0.70 * imgs_t
    _, extras = model(x_t, t_probe, labels_t, edges_t, colors_t, return_extras=True)

    # Attention received by each condition token (column-sum / mean over queries & heads) -> (B, 16, 16)
    sa_map = extras["self_attn"].mean(dim=(1, 2)).reshape(-1, 16, 16).cpu().numpy()
    edge_attn_map = extras["cross_attn_edge"].mean(dim=(1, 2)).reshape(-1, 16, 16).cpu().numpy()
    color_attn_map = extras["cross_attn_color"].mean(dim=(1, 2)).reshape(-1, 16, 16).cpu().numpy()
    gate_spatial = extras["gate_weights"].reshape(-1, 16, 16, 2).cpu().numpy()  # [..., 0]=g_edge, [..., 1]=g_color

    # --- Fig 3: Cross-Modal Attention Maps ---
    fig3, axes = plt.subplots(len(chosen_classes), 5, figsize=(13.5, 11.2), gridspec_kw={"wspace": 0.12, "hspace": 0.22})
    col_titles = [
        "Target Image\n(STL-10 64×64)",
        "Edge Condition\n(Sobel Map)",
        "Self-Attention\n(Visual Tokens)",
        "Cross-Attn: Edge\n(Structural Focus)",
        "Cross-Attn: Color\n(Chromatic Focus)",
    ]
    for r in range(len(chosen_classes)):
        axes[r, 0].imshow(to_rgb01(sample_imgs[r].numpy()))
        axes[r, 0].set_ylabel(STL10_CLASSES[chosen_classes[r]].capitalize(), fontsize=10, fontweight="bold")
        axes[r, 1].imshow(np.clip((sample_edges[r][0].numpy() + 1.0) * 0.5, 0, 1), cmap="gray")
        axes[r, 2].imshow(sa_map[r], cmap="inferno", interpolation="bilinear")
        axes[r, 3].imshow(edge_attn_map[r], cmap="magma", interpolation="bilinear")
        axes[r, 4].imshow(color_attn_map[r], cmap="viridis", interpolation="bilinear")
        for c_i in range(5):
            axes[r, c_i].set_xticks([])
            axes[r, c_i].set_yticks([])
            if r == 0:
                axes[r, c_i].set_title(col_titles[c_i], fontsize=9.8)

    fig3.suptitle(
        "Transformer Self-Attention vs. Dual-Source Cross-Modal Attention Maps (MS-DiT, t = 0.70)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig3.savefig(fig_dir / "fig3_cross_attention_maps.png")
    plt.close(fig3)

    # --- Fig 4: Adaptive Gate Dynamics Across Timesteps t in [0,1] + Spatial Gate Heatmaps ---
    # Compute timestep dynamics averaged over 64 held-out test samples
    batch_imgs = torch.from_numpy(te_x[:64].copy()).float().to(device) / 127.5 - 1.0
    batch_edges, batch_colors = extract_multi_source_conditions(batch_imgs)
    batch_labels = torch.from_numpy(te_y[:64]).long().to(device)
    batch_noise = torch.randn_like(batch_imgs)

    t_grid = np.linspace(0.05, 0.95, 19)
    mean_g_edge, std_g_edge, mean_g_color = [], [], []
    edge_strength_corr = []

    for tv in t_grid:
        t_vec = torch.full((64,), float(tv), device=device)
        xt_b = (1.0 - tv) * batch_noise + tv * batch_imgs
        _, ex_b = model(xt_b, t_vec, batch_labels, batch_edges, batch_colors, return_extras=True)
        gw = ex_b["gate_weights"].cpu().numpy()  # (64, 256, 2)
        mean_g_edge.append(float(gw[:, :, 0].mean()))
        std_g_edge.append(float(gw[:, :, 0].std()))
        mean_g_color.append(float(gw[:, :, 1].mean()))

    # Spatial correlation between local edge intensity and g_edge at t=0.70
    edge_16 = F.adaptive_avg_pool2d((edges_t[:, 0:1] + 1.0) * 0.5, (16, 16)).squeeze(1).cpu().numpy()
    for r in range(len(chosen_classes)):
        corr = np.corrcoef(edge_16[r].ravel(), gate_spatial[r, :, :, 0].ravel())[0, 1]
        edge_strength_corr.append(float(corr))

    fig4 = plt.figure(figsize=(14.5, 7.6))
    gs4 = fig4.add_gridspec(2, 5, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.18)

    ax_dyn = fig4.add_subplot(gs4[0, :])
    ax_dyn.plot(t_grid, mean_g_edge, "-o", color="#dc2626", lw=2.3, markersize=5, label="Structural Edge Gate Weight ($g_{\\mathrm{edge}}$)")
    ax_dyn.fill_between(
        t_grid,
        np.array(mean_g_edge) - np.array(std_g_edge),
        np.array(mean_g_edge) + np.array(std_g_edge),
        color="#dc2626",
        alpha=0.14,
    )
    ax_dyn.plot(t_grid, mean_g_color, "-s", color="#2563eb", lw=2.3, markersize=5, label="Chromatic Color Gate Weight ($g_{\\mathrm{color}}$)")
    ax_dyn.set_xlabel("Rectified Flow Timestep $t$  (0.0 = Pure Noise  →  1.0 = Clean Image)")
    ax_dyn.set_ylabel("Adaptive Gate Weight")
    ax_dyn.set_ylim(0.0, 1.0)
    ax_dyn.set_title("(a) Dynamic Evolution of Adaptive Cross-Modal Gate Weights Across Denoising Timesteps (N = 64 Test Images)")
    ax_dyn.grid(True, linestyle="--", alpha=0.35)
    ax_dyn.legend(frameon=True, loc="upper right")

    for r in range(len(chosen_classes)):
        ax_sp = fig4.add_subplot(gs4[1, r])
        im = ax_sp.imshow(gate_spatial[r, :, :, 0], cmap="coolwarm", vmin=0.2, vmax=0.8, interpolation="bilinear")
        ax_sp.set_title(f"{STL10_CLASSES[chosen_classes[r]].capitalize()}\nSpatial $g_{{\\mathrm{{edge}}}}$", fontsize=9.2)
        ax_sp.set_xticks([])
        ax_sp.set_yticks([])
        if r == len(chosen_classes) - 1:
            cbar = fig4.colorbar(im, ax=ax_sp, fraction=0.046, pad=0.04)
            cbar.set_label("$g_{\\mathrm{edge}}$")

    fig4.suptitle("Adaptive Cross-Modal Gating (ACMG) Timestep & Spatial Analysis", fontsize=13, fontweight="bold", y=0.99)
    fig4.savefig(fig_dir / "fig4_adaptive_gate_dynamics.png")
    plt.close(fig4)

    return {
        "gate_t_start_edge": round(mean_g_edge[0], 4),
        "gate_t_mid_edge": round(mean_g_edge[len(mean_g_edge) // 2], 4),
        "gate_t_end_edge": round(mean_g_edge[-1], 4),
        "gate_t_start_color": round(mean_g_color[0], 4),
        "gate_t_mid_color": round(mean_g_color[len(mean_g_color) // 2], 4),
        "gate_t_end_color": round(mean_g_color[-1], 4),
    }


@torch.no_grad()
def plot_fig5_trajectory_and_tsne(
    te_x: np.ndarray,
    te_y: np.ndarray,
    out_dir: Path,
    fig_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> Dict:
    model = MSDiT(
        img_size=64, patch_size=4, in_channels=3, hidden_size=256,
        depth=6, num_heads=8, mlp_ratio=4.0, num_classes=NUM_CLASSES, mode="ms_dit",
    ).to(device)
    model.load_state_dict(torch.load(out_dir / "ms_dit" / "ema_model.pt", map_location=device))
    model.eval()

    # 3 representative images for trajectory visualization
    cls_ids = [0, 2, 8]  # airplane, car, ship
    imgs_l, edges_l, colors_l = [], [], []
    for c in cls_ids:
        idx = np.where(te_y == c)[0][2]
        im = torch.from_numpy(te_x[idx].copy()).float() / 127.5 - 1.0
        ed, co = extract_multi_source_conditions(im)
        imgs_l.append(im)
        edges_l.append(ed)
        colors_l.append(co)

    edges_t = torch.stack(edges_l).to(device)
    colors_t = torch.stack(colors_l).to(device)
    labels_t = torch.tensor(cls_ids, dtype=torch.long, device=device)

    _, info = sample_rectified_flow(model, labels_t, edges_t, colors_t, steps=40, cfg_scale=1.0, seed=seed, record_trajectory=True)
    traj = info["trajectory"]  # list of (t_val, tensor(3,3,64,64))

    # --- Fig 5a: Denoising Trajectory ---
    n_cols = len(traj) + 1
    fig5a, axes_t = plt.subplots(len(cls_ids), n_cols, figsize=(14.0, 5.8), gridspec_kw={"wspace": 0.06, "hspace": 0.12})
    for r in range(len(cls_ids)):
        for c_i, (tv, img_batch) in enumerate(traj):
            axes_t[r, c_i].imshow(to_rgb01(img_batch[r].numpy()))
            axes_t[r, c_i].set_xticks([])
            axes_t[r, c_i].set_yticks([])
            if r == 0:
                axes_t[r, c_i].set_title(f"$t = {tv:.2f}$", fontsize=10)
            if c_i == 0:
                axes_t[r, c_i].set_ylabel(STL10_CLASSES[cls_ids[r]].capitalize(), fontsize=10, fontweight="bold")
        axes_t[r, -1].imshow(to_rgb01(imgs_l[r].numpy()))
        axes_t[r, -1].set_xticks([])
        axes_t[r, -1].set_yticks([])
        if r == 0:
            axes_t[r, -1].set_title("Ground Truth", fontsize=10, fontweight="bold")

    fig5a.suptitle("MS-DiT Rectified Flow Generation Trajectory from Gaussian Noise ($t=0$) to Final Image ($t=1$)", fontsize=12.5, fontweight="bold", y=0.99)
    fig5a.savefig(fig_dir / "fig5_denoising_trajectory.png")
    plt.close(fig5a)

    # --- Fig 5b: t-SNE of Generated Image Feature Distributions (Real vs. Ablation Models) ---
    fig5b, axes_ts = plt.subplots(1, 3, figsize=(15.0, 4.8), gridspec_kw={"wspace": 0.16})
    compare_modes = ["sem_only", "concat", "ms_dit"]
    tsne_stats = {}

    for ax, mode, panel in zip(axes_ts, compare_modes, ["(a)", "(b)", "(c)"]):
        npz = np.load(out_dir / mode / "eval_outputs.npz")
        feats = npz["eval_gen_feats"]
        y = npz["labels"]
        sil = float(silhouette_score(feats, y))
        dbi = float(davies_bouldin_score(feats, y))
        tsne_stats[mode] = {"silhouette": round(sil, 4), "davies_bouldin": round(dbi, 4)}

        emb = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=seed).fit_transform(feats)
        for c in range(NUM_CLASSES):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.82, color=CLASS_COLORS[c], label=STL10_CLASSES[c] if mode == "ms_dit" else None)
        ax.set_title(f"{panel} {MODE_LABELS[mode]}\nSilhouette = {sil:.3f} (↑) | DBI = {dbi:.3f} (↓)")
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes_ts[-1].get_legend_handles_labels()
    fig5b.legend(handles, labels, loc="lower center", ncol=5, markerscale=2.0, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, -0.10))
    fig5b.suptitle("t-SNE Feature Space Visualization of Generated Images (N = 1,000 Test Samples)", fontsize=12.5, fontweight="bold", y=1.01)
    fig5b.savefig(fig_dir / "fig6_tsne_feature_space.png")
    plt.close(fig5b)

    return tsne_stats


@torch.no_grad()
def plot_fig6_disentangled_control(
    te_x: np.ndarray,
    te_y: np.ndarray,
    out_dir: Path,
    fig_dir: Path,
    device: torch.device,
) -> None:
    """Demonstrate disentangled multi-source control: fixed structure + swapped color palettes."""
    model = MSDiT(
        img_size=64, patch_size=4, in_channels=3, hidden_size=256,
        depth=6, num_heads=8, mlp_ratio=4.0, num_classes=NUM_CLASSES, mode="ms_dit",
    ).to(device)
    model.load_state_dict(torch.load(out_dir / "ms_dit" / "ema_model.pt", map_location=device))
    model.eval()

    # 4 structure sources (car, airplane, ship, horse) x 4 color palette sources
    struct_cls = [2, 0, 8, 6]
    struct_imgs, struct_edges, struct_labels = [], [], []
    for c in struct_cls:
        idx = np.where(te_y == c)[0][4]
        im = torch.from_numpy(te_x[idx].copy()).float() / 127.5 - 1.0
        ed, _ = extract_multi_source_conditions(im)
        struct_imgs.append(im)
        struct_edges.append(ed)
        struct_labels.append(c)

    # 4 visually distinct color palette donors (different sky/grass/sunset/ocean tones)
    color_donors = [
        np.where(te_y == 0)[0][5],  # blue sky tone
        np.where(te_y == 4)[0][3],  # green forest tone
        np.where(te_y == 2)[0][7],  # warm/red-gray tone
        np.where(te_y == 8)[0][6],  # deep ocean tone
    ]
    donor_imgs, donor_colors = [], []
    for idx in color_donors:
        im = torch.from_numpy(te_x[idx].copy()).float() / 127.5 - 1.0
        _, co = extract_multi_source_conditions(im)
        donor_imgs.append(im)
        donor_colors.append(co)

    fig, axes = plt.subplots(len(struct_cls) + 1, len(color_donors) + 2, figsize=(11.5, 9.2), gridspec_kw={"wspace": 0.08, "hspace": 0.08})

    # Top row: corner blank, blank, then 4 color palette donors
    axes[0, 0].axis("off")
    axes[0, 1].axis("off")
    for j in range(len(color_donors)):
        axes[0, j + 2].imshow(to_rgb01(donor_colors[j].numpy()))
        axes[0, j + 2].set_title(f"Color Source {j+1}", fontsize=9.5, fontweight="bold")
        axes[0, j + 2].set_xticks([])
        axes[0, j + 2].set_yticks([])

    for i in range(len(struct_cls)):
        axes[i + 1, 0].imshow(to_rgb01(struct_imgs[i].numpy()))
        axes[i + 1, 0].set_ylabel(STL10_CLASSES[struct_cls[i]].capitalize(), fontsize=9.5, fontweight="bold")
        axes[i + 1, 1].imshow(np.clip((struct_edges[i][0].numpy() + 1.0) * 0.5, 0, 1), cmap="gray")
        if i == 0:
            axes[i + 1, 0].set_title("Orig. Image", fontsize=9.2)
            axes[i + 1, 1].set_title("Edge Cond.", fontsize=9.2)
        axes[i + 1, 0].set_xticks([])
        axes[i + 1, 0].set_yticks([])
        axes[i + 1, 1].set_xticks([])
        axes[i + 1, 1].set_yticks([])

        # Generate with fixed edge + swapped color palettes
        edges_b = struct_edges[i].unsqueeze(0).repeat(len(color_donors), 1, 1, 1).to(device)
        colors_b = torch.stack(donor_colors).to(device)
        labels_b = torch.full((len(color_donors),), struct_labels[i], dtype=torch.long, device=device)

        gen_b, _ = sample_rectified_flow(model, labels_b, edges_b, colors_b, steps=40, cfg_scale=1.0, seed=77 + i)
        for j in range(len(color_donors)):
            axes[i + 1, j + 2].imshow(to_rgb01(gen_b[j].cpu().numpy()))
            axes[i + 1, j + 2].set_xticks([])
            axes[i + 1, j + 2].set_yticks([])

    fig.suptitle(
        "Disentangled Multi-Source Control: Fixed Structural Edge + Swapped Chromatic Color Palettes (MS-DiT)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(fig_dir / "fig7_disentangled_control.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MS-DiT visualizations on STL-10")
    parser.add_argument("--data-dir", type=str, default="/home/temp/xiangsi/ms_dit_gen/data")
    parser.add_argument("--output-dir", type=str, default="/home/temp/xiangsi/ms_dit_gen/outputs")
    parser.add_argument("--copy-to-dir", type=str, default="")
    args = parser.parse_args()

    setup_style()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, te_x, te_y = load_stl10_splits(args.data_dir, img_size=64, test_per_class=300, seed=summary["config"]["seed"])

    print("Generating Fig 1: Generation gallery...")
    plot_fig1_gallery(out_dir, fig_dir)

    print("Generating Fig 2: Quantitative ablation & loss curves...")
    plot_fig2_ablation(out_dir, summary, fig_dir)

    print("Generating Fig 3 & Fig 4: Cross-modal attention maps & adaptive gate dynamics...")
    gate_stats = plot_fig3_and_fig4_attention_and_gates(te_x, te_y, out_dir, fig_dir, device)

    print("Generating Fig 5 & Fig 6: Denoising trajectory & t-SNE feature space...")
    tsne_stats = plot_fig5_trajectory_and_tsne(te_x, te_y, out_dir, fig_dir, device, seed=summary["config"]["seed"])

    print("Generating Fig 7: Disentangled multi-source control demo...")
    plot_fig6_disentangled_control(te_x, te_y, out_dir, fig_dir, device)

    vis_metrics = {"gate_dynamics": gate_stats, "tsne_cluster_metrics": tsne_stats}
    with open(out_dir / "visualization_metrics.json", "w", encoding="utf-8") as f:
        json.dump(vis_metrics, f, indent=2)

    if args.copy_to_dir:
        dest = Path(args.copy_to_dir)
        dest.mkdir(parents=True, exist_ok=True)
        for png in sorted(fig_dir.glob("*.png")):
            shutil.copy2(png, dest / png.name)
        print(f"Copied {len(list(fig_dir.glob('*.png')))} figures to {dest}")

    print("All visualizations generated successfully!")
    print(json.dumps(vis_metrics, indent=2))


if __name__ == "__main__":
    main()
