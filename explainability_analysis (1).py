#!/usr/bin/env python3
"""
Explainability analysis for FPEF, FMACNN, TFD, and FFDL.

Expected input directory:
    Explainability_Analysis/
        shap_FPEF.npy
        shap_FMACNN.npy
        shap_TFD.npy
        shap_FFDL.npy
        attention_FPEF.npy
        attention_FMACNN.npy
        attention_TFD.npy
        attention_FFDL.npy
        region_masks.npz

Supported SHAP formats:
    (N, 10)    : one absolute/ signed SHAP value per facial region
    (N, H, W)  : spatial SHAP maps, aggregated over each region mask

Attention format:
    (N, H, W) : nonnegative spatial attention maps

IMPORTANT:
- Use the same held-out samples, ordering, explained class/output scale,
  SHAP background strategy, and facial-region definitions for all models.
- This script does not generate SHAP values or attention maps. It analyzes
  arrays exported from your trained models.
- The radial-bias function below computes attention-weighted normalized
  distance from a specified centre. It is an example operational definition.
  If your manuscript already defines radial bias differently, replace this
  function with that exact definition and apply it identically to all models.
- Correlations are exploratory: each model has only 10 regional pairs.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

# ----------------------------- CONFIG -----------------------------

BASE_DIR = Path("Explainability_Analysis")
OUTPUT_DIR = BASE_DIR / "Results"

MODELS = ["FPEF", "FMACNN", "TFD", "FFDL"]

REGIONS = [
    "Nose",
    "Left Eye",
    "Right Eye",
    "Mouth",
    "Peripheral Region",
    "Forehead",
    "Left Cheek",
    "Right Cheek",
    "Hair",
    "Jaw",
]

# Set to (center_y, center_x) if you have a consistent facial-landmark
# centre for every sample/map. None uses the image centre.
RADIAL_CENTER = None

# If attention maps contain small negative numerical noise, set a tolerance.
NEGATIVE_TOLERANCE = 1e-8

# ----------------------------- UTILITIES -----------------------------

def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")


def load_region_masks():
    path = BASE_DIR / "region_masks.npz"
    require_file(path)

    archive = np.load(path)
    missing = [r for r in REGIONS if r not in archive.files]
    if missing:
        raise ValueError(
            "region_masks.npz is missing mask(s): " + ", ".join(missing)
        )

    masks = {r: np.asarray(archive[r]).astype(bool) for r in REGIONS}
    shapes = {m.shape for m in masks.values()}

    if len(shapes) != 1:
        raise ValueError("All region masks must have the same 2-D shape.")

    shape = next(iter(shapes))
    if len(shape) != 2:
        raise ValueError("Each facial-region mask must be a 2-D array.")

    for region, mask in masks.items():
        if not mask.any():
            raise ValueError(f"The mask for '{region}' contains no pixels.")

    stack = np.stack([masks[r] for r in REGIONS], axis=0)
    overlap_count = stack.sum(axis=0)
    if np.any(overlap_count > 1):
        raise ValueError(
            "Region masks overlap. Make them mutually exclusive or define "
            "and document an explicit pixel-allocation rule."
        )

    return masks, shape


def load_shap(model: str, masks, image_shape):
    path = BASE_DIR / f"shap_{model}.npy"
    require_file(path)
    values = np.load(path, allow_pickle=False)

    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} contains NaN or infinite values.")

    if values.ndim == 2:
        if values.shape[1] != len(REGIONS):
            raise ValueError(
                f"{path.name} has shape {values.shape}; expected (N, 10)."
            )
        # Absolute values are taken before averaging, as required for mean |SHAP|.
        return np.abs(values.astype(float))

    if values.ndim == 3:
        if values.shape[1:] != image_shape:
            raise ValueError(
                f"{path.name} spatial shape {values.shape[1:]} does not "
                f"match mask shape {image_shape}."
            )

        absolute_maps = np.abs(values.astype(float))
        regional = []
        for region in REGIONS:
            # Per-sample average absolute SHAP within each region.
            regional.append(
                absolute_maps[:, masks[region]].mean(axis=1)
            )
        return np.column_stack(regional)

    raise ValueError(
        f"{path.name} must have shape (N, 10) or (N, H, W). "
        "For multi-class SHAP outputs, select the same target class first."
    )


def load_attention(model: str, expected_n: int, image_shape):
    path = BASE_DIR / f"attention_{model}.npy"
    require_file(path)
    attention = np.load(path, allow_pickle=False).astype(float)

    if attention.ndim == 4 and attention.shape[-1] == 1:
        attention = attention[..., 0]

    if attention.ndim != 3:
        raise ValueError(
            f"{path.name} must have shape (N, H, W), optionally (N,H,W,1)."
        )
    if attention.shape[0] != expected_n:
        raise ValueError(
            f"{model}: SHAP has {expected_n} samples but attention has "
            f"{attention.shape[0]}. Ensure identical samples and ordering."
        )
    if attention.shape[1:] != image_shape:
        raise ValueError(
            f"{model}: attention map shape {attention.shape[1:]} does not "
            f"match mask shape {image_shape}."
        )
    if not np.isfinite(attention).all():
        raise ValueError(f"{path.name} contains NaN or infinite values.")
    if np.min(attention) < -NEGATIVE_TOLERANCE:
        raise ValueError(
            f"{path.name} contains negative values. Export a suitable "
            "nonnegative attention representation before normalization."
        )

    return np.maximum(attention, 0.0)


def make_radial_distance_map(image_shape):
    height, width = image_shape
    if RADIAL_CENTER is None:
        cy = (height - 1) / 2.0
        cx = (width - 1) / 2.0
    else:
        cy, cx = RADIAL_CENTER

    yy, xx = np.mgrid[0:height, 0:width]
    distance = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_distance = distance.max()

    if max_distance <= 0:
        raise ValueError("Cannot calculate radial distance for this image size.")

    return distance / max_distance


def normalize_attention(attention):
    """Normalize each sample's nonnegative attention map to sum to one."""
    totals = attention.sum(axis=(1, 2), keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("At least one attention map has zero total attention.")
    return attention / totals


def regional_attention_means(attention_normalized, masks):
    """Mean fraction of total attention assigned to each facial region."""
    output = []
    for region in REGIONS:
        per_sample_mass = attention_normalized[:, masks[region]].sum(axis=1)
        output.append(float(per_sample_mass.mean()))
    return np.asarray(output)


def attention_radial_bias(attention_normalized, radial_map):
    """
    Attention-weighted mean normalized radial distance.

    0 means attention is concentrated at the chosen centre;
    values nearer 1 mean attention is farther from that centre.
    This is not interchangeable with a different radial-bias definition.
    """
    per_sample = (
        attention_normalized * radial_map[None, :, :]
    ).sum(axis=(1, 2))
    return float(per_sample.mean()), per_sample


def safe_correlation(x, y):
    """Return correlation coefficients; constant vectors yield NaN."""
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan, np.nan

    sp = spearmanr(x, y)
    pe = pearsonr(x, y)
    return float(sp.statistic), float(sp.pvalue), float(pe.statistic), float(pe.pvalue)


# ----------------------------- MAIN ANALYSIS -----------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    masks, image_shape = load_region_masks()
    radial_map = make_radial_distance_map(image_shape)

    shap_mean = {}
    shap_percent = {}
    attention_region = {}
    radial_scores = {}
    correlation_rows = []

    sample_counts = {}

    for model in MODELS:
        print(f"Processing {model} ...")

        shap_matrix = load_shap(model, masks, image_shape)
        n_samples = shap_matrix.shape[0]
        sample_counts[model] = n_samples

        attention = load_attention(model, n_samples, image_shape)
        attention_norm = normalize_attention(attention)

        # Regional mean absolute SHAP across test samples.
        means = shap_matrix.mean(axis=0)
        total = means.sum()
        if total <= 0:
            raise ValueError(f"{model}: total regional SHAP importance is zero.")

        shap_mean[model] = means
        shap_percent[model] = 100.0 * means / total

        # Regional attention masses are averaged over samples.
        attn_means = regional_attention_means(attention_norm, masks)
        attention_region[model] = attn_means

        # Common spatial radial-distance definition.
        rb, _ = attention_radial_bias(attention_norm, radial_map)
        radial_scores[model] = rb

        rho, rho_p, r, r_p = safe_correlation(means, attn_means)
        correlation_rows.append({
            "Model": model,
            "Spearman_rho": rho,
            "Spearman_p_value": rho_p,
            "Pearson_r": r,
            "Pearson_p_value": r_p,
            "Number_of_regions": len(REGIONS),
            "Number_of_test_samples": n_samples,
        })

    if len(set(sample_counts.values())) != 1:
        raise ValueError(
            "The four models have different test-sample counts. Use the same "
            "held-out sample set and ordering for a fair comparison."
        )

    # ----------------------------- CSV TABLES -----------------------------

    def regional_table(data, filename, value_name):
        df = pd.DataFrame({"Facial region": REGIONS})
        for model in MODELS:
            df[model] = data[model]
        df.to_csv(OUTPUT_DIR / filename, index=False)
        return df

    mean_df = regional_table(
        shap_mean, "Regional_Mean_Absolute_SHAP.csv", "Mean absolute SHAP"
    )
    percent_df = regional_table(
        shap_percent, "Normalized_Regional_SHAP_Percent.csv", "SHAP percent"
    )
    attention_df = regional_table(
        attention_region, "Regional_Attention_Contribution.csv",
        "Regional attention"
    )

    radial_df = pd.DataFrame({
        "Model": MODELS,
        "Attention_weighted_normalized_radial_distance": [
            radial_scores[m] for m in MODELS
        ],
    })
    radial_df.to_csv(OUTPUT_DIR / "Radial_Bias_Comparison.csv", index=False)

    corr_df = pd.DataFrame(correlation_rows)
    corr_df.to_csv(OUTPUT_DIR / "SHAP_Attention_Correlation.csv", index=False)

    # ----------------------------- RADAR PLOTS -----------------------------

    angles = np.linspace(0, 2 * np.pi, len(REGIONS), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]

    def radar_plot(values_by_model, filename, title, radial_limit, radial_label):
        fig, axes = plt.subplots(
            2, 2, figsize=(14, 11), subplot_kw={"polar": True}
        )
        axes = axes.ravel()

        for ax, model in zip(axes, MODELS):
            values = np.asarray(values_by_model[model], dtype=float)
            closed_values = np.r_[values, values[0]]

            ax.plot(closed_angles, closed_values, marker="o", linewidth=2)
            ax.fill(closed_angles, closed_values, alpha=0.18)
            ax.set_xticks(angles)
            ax.set_xticklabels(REGIONS, fontsize=8)
            ax.set_ylim(0, radial_limit)
            ax.set_title(model, fontsize=12, fontweight="bold", pad=18)
            ax.grid(True, linestyle="--", alpha=0.6)

        fig.suptitle(title, fontsize=15, fontweight="bold", y=0.99)
        fig.text(0.5, 0.015, radial_label, ha="center", fontsize=9)
        fig.tight_layout(rect=[0, 0.035, 1, 0.96])
        fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    all_raw = np.concatenate([shap_mean[m] for m in MODELS])
    raw_limit = float(all_raw.max() * 1.12)
    radar_plot(
        shap_mean,
        "SHAP_Radar_Common_Raw_Scale.png",
        "Regional Mean Absolute SHAP Across Four Models",
        raw_limit,
        "Common radial axis: mean absolute SHAP value",
    )

    radar_plot(
        shap_percent,
        "SHAP_Radar_Normalized_Percent.png",
        "Normalized Regional SHAP Contributions",
        100.0,
        "Each model's regional contributions sum to 100%",
    )

    # ----------------------------- HEATMAP -----------------------------

    matrix = np.vstack([shap_percent[m] for m in MODELS])
    fig, ax = plt.subplots(figsize=(13, 5))
    image = ax.imshow(matrix, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(REGIONS)))
    ax.set_xticklabels(REGIONS, rotation=35, ha="right")
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS)
    ax.set_title("Normalized Regional SHAP Contributions (%)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Contribution (%)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "Normalized_SHAP_Heatmap.png", dpi=300)
    plt.close(fig)

    # ----------------------------- CORRELATION PLOT -----------------------------

    corr_values = [row["Spearman_rho"] for row in correlation_rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(MODELS, corr_values)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("Spearman correlation (rho)")
    ax.set_title("Regional SHAP–Attention Association")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, value in zip(bars, corr_values):
        if np.isfinite(value):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.04 if value >= 0 else -0.08),
                f"{value:.3f}",
                ha="center",
                va="center",
            )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "SHAP_Attention_Correlation.png", dpi=300)
    plt.close(fig)

    # ----------------------------- SUMMARY -----------------------------

    print("\nAnalysis completed. Results saved to:", OUTPUT_DIR.resolve())
    print("\nRegional mean absolute SHAP:")
    print(mean_df.round(6).to_string(index=False))
    print("\nNormalized regional SHAP (%):")
    print(percent_df.round(3).to_string(index=False))
    print("\nRegional attention contribution:")
    print(attention_df.round(5).to_string(index=False))
    print("\nRadial-bias results:")
    print(radial_df.round(6).to_string(index=False))
    print("\nSHAP-attention correlations:")
    print(corr_df.round(4).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
