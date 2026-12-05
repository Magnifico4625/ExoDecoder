"""Build publication-grade release visuals for ExoDecoder from shipped derived results.

By default reads from ``results/`` (included in the release repository) so the
scientific figures rebuild cleanly offline:
  - docs/assets/mars-marci-holdout-sectors.png
  - docs/assets/mars-marci-replication-sols.png
  - docs/assets/synthetic-identifiability-pair.png

Optionally accepts ``--demo-dir`` and ``--demo-stdout`` to rebuild
``docs/assets/quickstart-demo-run.gif`` from a live ``exodecoder demo`` run.
Recomputing the underlying CSV/JSON tables from raw spacecraft pixels requires
external NASA PDS4 MARCI or DSCOVR EPIC downloads (see docs/data-sources.md).
"""

import argparse
import csv
import json
import os
import tempfile
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


UNIFORM_COLOR = "#64748B"
HARMONIC_COLOR = "#0F766E"
ACCENT_ORANGE = "#D97706"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
GRID_LIGHT = "#E2E8F0"
BG_WHITE = "#FFFFFF"
BG_PANEL = "#F8FAFC"


def _setup_matplotlib(cache_dir: Path):
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": BG_WHITE,
        "axes.facecolor": BG_WHITE,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "text.color": TEXT_DARK,
        "axes.labelcolor": TEXT_DARK,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
    })
    return plt


def _resolve_marci_holdout(results_root: Path, data_root: Path | None) -> Path:
    shipped = results_root / "mars-marci" / "holdout"
    if (shipped / "metrics.json").is_file():
        return shipped
    if data_root is not None:
        return data_root / "mars-marci-sector-holdout" / "result"
    raise FileNotFoundError("Could not find MARCI holdout derived results under results/ or --data-root")


def _resolve_marci_replication(results_root: Path, data_root: Path | None) -> Path:
    shipped = results_root / "mars-marci" / "replication"
    if (shipped / "metrics.json").is_file():
        return shipped
    if data_root is not None:
        return data_root / "mars-marci-sector-replication" / "result"
    raise FileNotFoundError("Could not find MARCI replication derived results under results/ or --data-root")


def build_marci_holdout_chart(holdout_dir: Path, out_path: Path, plt) -> None:
    metrics = json.loads((holdout_dir / "metrics.json").read_text(encoding="utf-8"))
    with (holdout_dir / "phases.csv").open(encoding="utf-8", newline="") as handle:
        phases = list(csv.DictReader(handle))

    sectors = ["NW", "NE", "SW", "SE"]
    u_vals = [metrics["models"]["uniform"]["sector_mse"][s] for s in sectors] + [
        metrics["models"]["uniform"]["sector_mse_sum"]
    ]
    h_vals = [metrics["models"]["harmonic"]["sector_mse"][s] for s in sectors] + [
        metrics["models"]["harmonic"]["sector_mse_sum"]
    ]
    categories = ["NW", "NE", "SW", "SE", "Sum\n(4 sectors)"]

    fig = plt.figure(figsize=(9.4, 7.6), dpi=170, constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.35], hspace=0.14)

    ax_bar = fig.add_subplot(gs[0])
    ax_bar.set_facecolor(BG_PANEL)
    x = np.arange(len(categories))
    width = 0.35
    bars_u = ax_bar.bar(x - width / 2, [v * 1e4 for v in u_vals], width, label="Uniform baseline", color=UNIFORM_COLOR)
    bars_h = ax_bar.bar(x + width / 2, [v * 1e4 for v in h_vals], width, label="First longitudinal harmonic", color=HARMONIC_COLOR)

    for idx, (bu, bh, uv, hv) in enumerate(zip(bars_u, bars_h, u_vals, h_vals, strict=True)):
        pct = 100.0 * (uv - hv) / uv
        top = max(bu.get_height(), bh.get_height())
        weight = "bold" if idx == 4 else "semibold"
        color = HARMONIC_COLOR if idx == 4 else TEXT_DARK
        label = f"-{pct:.2f}%" if idx == 4 else f"-{pct:.1f}%"
        ax_bar.text(x[idx], top + 0.45, label, ha="center", va="bottom", fontsize=10 if idx < 4 else 11,
                    fontweight=weight, color=color)

    ax_bar.axvline(3.5, color="#CBD5E1", linestyle="--", linewidth=1.0)
    ax_bar.set_xticks(x, categories, fontsize=10.5)
    ax_bar.set_ylabel("MSE (×10⁻⁴ rel. mosaic units²)")
    ax_bar.set_ylim(0, max(u_vals) * 1e4 * 1.24)
    ax_bar.grid(axis="y", color=GRID_LIGHT, linewidth=0.8)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="upper left", frameon=True, facecolor=BG_WHITE, edgecolor="#CBD5E1", ncols=2)
    ax_bar.set_title("Quadrant & Summed MSE (lower is better)", loc="left", fontweight="bold", pad=8)

    sub_gs = gs[1].subgridspec(2, 2, wspace=0.12, hspace=0.24)
    lons = [float(row["longitude_east_deg"]) for row in phases]
    legend_handles = None
    for idx, sector in enumerate(sectors):
        ax = fig.add_subplot(sub_gs[idx // 2, idx % 2])
        obs = [float(row[f"observed_{sector}"]) for row in phases]
        uni = [float(row[f"uniform_{sector}"]) for row in phases]
        har = [float(row[f"harmonic_{sector}"]) for row in phases]
        l_u, = ax.plot(lons, uni, "--", color=UNIFORM_COLOR, linewidth=1.6, label="Uniform")
        l_h, = ax.plot(lons, har, "-", color=HARMONIC_COLOR, linewidth=2.1, label="First harmonic")
        l_o = ax.scatter(lons, obs, s=16, color=TEXT_DARK, zorder=4, label="MARCI 0° phase model")
        if legend_handles is None:
            legend_handles = [l_o, l_u, l_h]
        ax.set_title(f"{sector} quadrant", fontsize=10.3, fontweight="bold", loc="left", pad=4)
        ax.set_xlim(-8, 353)
        ax.set_xticks([0, 90, 180, 270, 345])
        ax.set_ylim(0.195, 0.295)
        ax.grid(color=GRID_LIGHT, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx // 2 == 1:
            ax.set_xlabel("Sub-observer East longitude (°)", fontsize=9.8)
        else:
            ax.set_xticklabels([])
        if idx % 2 == 0:
            ax.set_ylabel("Brightness", fontsize=9.8)
        else:
            ax.set_yticklabels([])

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.032),
        ncols=3,
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor="#CBD5E1",
        fontsize=9.2,
    )

    pct_total = metrics["sector_improvement_percent"]
    fig.suptitle(
        f"Mars MRO/MARCI Blind Holdout (653 nm) · -{pct_total:.2f}% Summed Sector MSE",
        fontsize=13.2, fontweight="bold", x=0.02, ha="left",
    )
    fig.supxlabel(
        "Control: D14_day33_band0004 (1 sol, 24 modeled views at 0° phase) · Disk-only fit on 3 disjoint mosaics (ridge = 0.001)",
        fontsize=8.6, color=TEXT_MUTED, y=0.004,
    )
    fig.get_layout_engine().set(rect=(0.01, 0.075, 0.99, 0.93))
    fig.savefig(out_path, dpi=170, facecolor=BG_WHITE, pad_inches=0.14)
    plt.close(fig)


def build_marci_replication_chart(holdout_dir: Path, repl_dir: Path, out_path: Path, plt) -> None:
    holdout = json.loads((holdout_dir / "metrics.json").read_text(encoding="utf-8"))
    repl = json.loads((repl_dir / "metrics.json").read_text(encoding="utf-8"))

    labels = [
        "D14_day33\n(Initial ref.\nMY32 · Ls 0.0°)",
        "F05_day18\n(MY32\nLs 179.9°)",
        "J15_day05\n(MY33\nLs 359.9°)",
        "J05_day04\n(MY33\nLs 179.8°)",
    ]
    uniforms = [holdout["models"]["uniform"]["sector_mse_sum"]] + [
        s["models"]["uniform"]["sector_mse_sum"] for s in repl["sols"]
    ]
    harmonics = [holdout["models"]["harmonic"]["sector_mse_sum"]] + [
        s["models"]["harmonic"]["sector_mse_sum"] for s in repl["sols"]
    ]
    improvements = [holdout["sector_improvement_percent"]] + [
        s["sector_improvement_percent"] for s in repl["sols"]
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=170, constrained_layout=True)
    ax.set_facecolor(BG_PANEL)
    x = np.arange(len(labels))
    width = 0.34
    b_u = ax.bar(x - width / 2, [v * 1e4 for v in uniforms], width, label="Uniform baseline", color=UNIFORM_COLOR)
    b_h = ax.bar(x + width / 2, [v * 1e4 for v in harmonics], width, label="First harmonic (frozen fit)", color=HARMONIC_COLOR)

    for idx, (bu, bh, pct) in enumerate(zip(b_u, b_h, improvements, strict=True)):
        top = max(bu.get_height(), bh.get_height())
        ax.text(x[idx], top + 0.45, f"-{pct:.2f}%", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color=HARMONIC_COLOR)

    ax.axvline(0.5, color="#94A3B8", linestyle="--", linewidth=1.1)
    ax.text(0.58, max(uniforms) * 1e4 * 1.15, "Blind Replication (3 / 3 wins, 0 losses)",
            fontsize=10.2, fontweight="bold", color=TEXT_DARK, ha="left")
    ax.set_xticks(x, labels, fontsize=9.8)
    ax.set_ylabel("Sum of 4 Quadrant MSE (×10⁻⁴ rel. mosaic units²)")
    ax.set_ylim(0, max(uniforms) * 1e4 * 1.28)
    ax.grid(axis="y", color=GRID_LIGHT, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor=BG_WHITE, edgecolor="#CBD5E1")
    fig.suptitle(
        "Mars MRO/MARCI Blind Replication (653 nm) · Frozen Model Across 3 New Sols",
        fontsize=12.4, fontweight="bold", x=0.02, ha="left",
    )
    fig.supxlabel(
        "Each bar pair = 1 control mosaic (24 modeled viewing longitudes at 0° phase angle, disjoint orbits)",
        fontsize=8.7, color=TEXT_MUTED,
    )
    fig.savefig(out_path, dpi=170, facecolor=BG_WHITE, pad_inches=0.14)
    plt.close(fig)


def build_synthetic_pair_chart(results_root: Path, data_root: Path | None, out_path: Path, plt) -> None:
    shipped = results_root / "synthetic-identifiability" / "mirror-pair-witness.json"
    if shipped.is_file():
        bundle = json.loads(shipped.read_text(encoding="utf-8"))
        turns = np.asarray(bundle["turns"])
        flux = np.asarray(bundle["flux"])
        sigma = np.asarray(bundle["sigma"])
        witness = bundle["witness"]
    elif data_root is not None:
        synth_dir = data_root / "reflected-map-identifiability"
        metrics = json.loads((synth_dir / "result/metrics.json").read_text(encoding="utf-8"))
        packets = {p["id"]: p for p in json.loads((synth_dir / "input.json").read_text(encoding="utf-8"))}
        exact_row = next(r for r in metrics["rows"] if r["case"] == "exact" and r["witness"])
        witness = exact_row["witness"]
        pkt = packets[exact_row["id"]]
        turns = np.asarray(pkt["turns"])
        flux = np.asarray(pkt["flux"])
        sigma = np.sqrt(np.diag(pkt["covariance"]))
    else:
        raise FileNotFoundError("Could not find synthetic witness data under results/ or --data-root")

    maps = np.asarray(witness["maps"])
    curves = np.asarray(witness["curves"])
    max_diff = float(np.max(np.abs(curves[0] - curves[1])))

    fig = plt.figure(figsize=(9.2, 6.0), dpi=170, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.05], hspace=0.18, wspace=0.08)

    titles = [
        f"Admissible Map A (North spot, contrast {witness['contrasts'][0]:+.3f})",
        f"Admissible Map B (South spot, contrast {witness['contrasts'][1]:+.3f})",
    ]
    im = None
    for col in range(2):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(
            maps[col], vmin=0, vmax=0.7, extent=(-180, 180, -1, 1),
            origin="lower", aspect="auto", interpolation="nearest", cmap="viridis",
        )
        ax.axhline(0, color="#FFFFFF", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.set_title(titles[col], fontsize=10.3, fontweight="bold", pad=6)
        ax.set_xlabel("Longitude (°)", fontsize=9.8)
        if col == 0:
            ax.set_ylabel("sin(latitude)", fontsize=9.8)
        else:
            ax.set_yticklabels([])
    cbar = fig.colorbar(im, ax=fig.axes[:2], shrink=0.92, pad=0.02)
    cbar.set_label("Effective albedo", fontsize=9.8)

    ax_curve = fig.add_subplot(gs[1, :])
    ax_curve.set_facecolor(BG_PANEL)
    ax_curve.errorbar(turns, flux, yerr=sigma, fmt="o", ms=4.5, color=TEXT_DARK,
                      ecolor="#64748B", elinewidth=1.2, capsize=2.5, label="Noisy observations (±1σ)", zorder=4)
    ax_curve.plot(turns, curves[0], "-", color=HARMONIC_COLOR, linewidth=2.4, label="Curve from Map A")
    ax_curve.plot(turns, curves[1], "--", color=ACCENT_ORANGE, linewidth=2.2, label="Curve from Map B (identical)")
    ax_curve.set_ylim(0.08, 0.315)
    ax_curve.set_xlabel("Rotational phase (turns)", fontsize=10.2)
    ax_curve.set_ylabel("Disk-integrated flux", fontsize=10.2)
    ax_curve.grid(color=GRID_LIGHT, linewidth=0.8)
    ax_curve.spines["top"].set_visible(False)
    ax_curve.spines["right"].set_visible(False)
    ax_curve.legend(loc="upper left", ncols=3, frameon=True, facecolor=BG_WHITE, edgecolor="#CBD5E1", fontsize=9.2)
    ax_curve.set_title(
        f"Shared Light Curve · Map RMS = {witness['rms']:.3f}, max |Flux A − Flux B| = {max_diff:.1e}, χ² = {witness['chi2'][0]:.2f}",
        loc="left", fontsize=10.3, fontweight="bold", pad=6,
    )

    fig.suptitle(
        "Why One Light Curve Cannot Recover Full Geography · Synthetic Mirror Pair",
        fontsize=12.8, fontweight="bold", x=0.02, ha="left",
    )
    fig.savefig(out_path, dpi=170, facecolor=BG_WHITE, pad_inches=0.14)
    plt.close(fig)


def build_quickstart_gif(demo_dir: Path, stdout_text: str, out_path: Path) -> None:
    """Create a 3-frame GIF from real captured stdout and real generated demo.png."""
    w, h = 920, 520
    try:
        font_mono = ImageFont.truetype("consola.ttf", 14)
        font_mono_bold = ImageFont.truetype("consolab.ttf", 15)
        font_ui = ImageFont.truetype("segoeui.ttf", 14)
        font_ui_bold = ImageFont.truetype("segoeuib.ttf", 16)
    except OSError:
        font_mono = ImageFont.load_default()
        font_mono_bold = font_mono
        font_ui = font_mono
        font_ui_bold = font_mono

    demo_metrics = json.loads((demo_dir / "result" / "metrics.json").read_text(encoding="utf-8"))
    counts = demo_metrics["counts"]
    preflight = demo_metrics["preflight"]

    def base_card(step_label: str):
        img = Image.new("RGB", (w, h), "#FFFFFF")
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, w - 1, h - 1], outline="#CBD5E1", width=2)
        draw.text((22, 16), "ExoDecoder Quickstart · Real Offline Demo Run", fill=TEXT_DARK, font=font_ui_bold)
        draw.text((w - 22, 18), step_label, fill=HARMONIC_COLOR, font=font_ui, anchor="ra")
        return img, draw

    f1, d1 = base_card("Step 1/3 · Run 1 command")
    d1.rounded_rectangle([20, 52, w - 20, h - 22], radius=10, fill="#0F172A")
    d1.text((38, 76), "PS C:\\ExoDecoder> .\\.venv\\Scripts\\exodecoder.exe demo --output exodecoder-demo",
            fill="#38BDF8", font=font_mono_bold)
    d1.text((38, 114), "Running offline synthetic reflected-light identifiability benchmark...",
            fill="#94A3B8", font=font_mono)
    d1.text((38, 144), "• Zero NASA archive downloads or Earthdata credentials required", fill="#CBD5E1", font=font_mono)
    d1.text((38, 170), "• Bundled 13-epoch EPIC-like cadence fixture", fill="#CBD5E1", font=font_mono)

    f2, d2 = base_card("Step 2/3 · Verified terminal output")
    d2.rounded_rectangle([20, 52, w - 20, h - 22], radius=10, fill="#0F172A")
    d2.text((38, 68), "PS C:\\ExoDecoder> .\\.venv\\Scripts\\exodecoder.exe demo --output exodecoder-demo",
            fill="#38BDF8", font=font_mono_bold)
    y = 98
    for raw_line in stdout_text.strip().splitlines():
        wrapped = textwrap.wrap(raw_line, width=92) or [""]
        for chunk in wrapped:
            color = "#4ADE80" if '"passed": true' in raw_line else "#E2E8F0"
            d2.text((38, y), chunk, fill=color, font=font_mono)
            y += 20

    f3, d3 = base_card("Step 3/3 · Generated artifact (result/demo.png)")
    demo_png = Image.open(demo_dir / "result" / "demo.png").convert("RGB")
    target_w = 500
    target_h = int(demo_png.height * target_w / demo_png.width)
    if target_h > h - 76:
        target_h = h - 76
        target_w = int(demo_png.width * target_h / demo_png.height)
    demo_resized = demo_png.resize((target_w, target_h), Image.Resampling.LANCZOS)
    f3.paste(demo_resized, (22, 54))
    d3.rectangle([22, 54, 22 + target_w, 54 + target_h], outline="#CBD5E1", width=1)

    panel_x = 22 + target_w + 20
    d3.rounded_rectangle([panel_x, 54, w - 22, h - 22], radius=8, fill="#F8FAFC", outline="#CBD5E1")
    d3.text((panel_x + 16, 72), "Generated artifacts", fill=TEXT_DARK, font=font_ui_bold)
    status_word = "PASSED" if demo_metrics["passed"] else "FAILED"
    summary_lines = [
        "• result/demo.png",
        "• result/report.md",
        "• result/metrics.json",
        "",
        f"Acceptance: {status_word}",
        f"• exact mirror: {counts['exact']}/8",
        f"• near-degenerate: {counts['near']}/8",
        f"• positive shift: {counts['positive']}/8",
        "",
        f"Mirror pair RMS: {preflight['map_rms']:.5f}",
        f"Max flux diff: {preflight['exact_max_abs']:.1f}",
        f"Near pair D: {preflight['near_d']:.3f}",
    ]
    sy = 104
    for line in summary_lines:
        col = HARMONIC_COLOR if status_word in line else TEXT_DARK
        fnt = font_ui_bold if status_word in line else font_ui
        d3.text((panel_x + 16, sy), line, fill=col, font=fnt)
        sy += 26

    frames = [
        f1.convert("P", palette=Image.Palette.ADAPTIVE),
        f2.convert("P", palette=Image.Palette.ADAPTIVE),
        f3.convert("P", palette=Image.Palette.ADAPTIVE),
    ]
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=[1600, 2800, 4400],
        loop=0,
        optimize=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Build ExoDecoder release assets from derived results")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--demo-dir", type=Path, default=None)
    parser.add_argument("--demo-stdout", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt = _setup_matplotlib(Path(tempfile.gettempdir()) / "exodecoder-mpl-cache")

    holdout_dir = _resolve_marci_holdout(args.results_root, args.data_root)
    repl_dir = _resolve_marci_replication(args.results_root, args.data_root)

    build_marci_holdout_chart(holdout_dir, args.out_dir / "mars-marci-holdout-sectors.png", plt)
    build_marci_replication_chart(holdout_dir, repl_dir, args.out_dir / "mars-marci-replication-sols.png", plt)
    build_synthetic_pair_chart(args.results_root, args.data_root, args.out_dir / "synthetic-identifiability-pair.png", plt)
    if args.demo_dir and args.demo_stdout:
        build_quickstart_gif(
            args.demo_dir,
            args.demo_stdout.read_text(encoding="utf-8"),
            args.out_dir / "quickstart-demo-run.gif",
        )


if __name__ == "__main__":
    main()
