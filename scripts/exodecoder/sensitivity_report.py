"""Report the exact feasibility limits and empirical exposure response."""

import numpy as np

from .reflected_sensitivity import FACTORS, REQUIRED, TRIALS


FAMILIES = {"spot": "Локальное пятно", "gradient": "Широтный градиент"}
DIRECTIONS = {"north": ("Север ярче", "#1161aa"), "south": ("Юг ярче", "#ad4930")}
CLASSIFICATION = {"both_signs": "оба знака допустимы", "north": "знак положительный",
                  "south": "знак отрицательный", "sensitive": "чувствителен к допуску",
                  "numerical_error": "численная диагностика"}


def describe(bounds):
    if bounds is None:
        return "—"
    low, high = bounds
    return f"[{low:+.5f}, {high:+.5f}]"


def write(root, exact, summary):
    lines = ["# Чувствительность 4×4 к межполушарному контрасту", "",
             "Режим `development`. Три экспозиции, 13 эпох и две формы сигнала при истинном "
             "контрасте ±0,0245. Контраст равен разности средних альбедо севера и юга по площади.",
             "", "## Бесшумные потоки", "",
             "| Карта | Оператор декодера | Уточнённая проекция | Вывод |",
             "| --- | --- | --- | --- |"]
    for family, family_label in FAMILIES.items():
        for direction, (label, _) in DIRECTIONS.items():
            case = exact[f"{family}_{direction}"]
            fits = case["fits"]
            lines.append(f"| {family_label}, {label.lower()} | {describe(fits['decoder_exact']['interval'])} | "
                         f"{describe(fits['projection_refined_exact']['interval'])} | {CLASSIFICATION[case['status']]} |")
    if any(case["status"] == "both_signs" for card, case in exact.items() if card != "null"):
        lines += ["", "Для строк с двумя допустимыми знаками карты-свидетели проверены при точном "
                  "равенстве потоков и независимой проекцией. При этой геометрии и сетке для таких "
                  "потоков неоднозначность сохраняется при любой экспозиции."]
    if any(case["status"] == "sensitive" for case in exact.values()):
        lines += ["", "Для строк, чувствительных к допуску, вывод меняется при сравнении точных "
                  "и ослабленных ограничений или при уточнении квадратуры."]
    lines += ["", "## Конечная экспозиция", "",
              "В каждой ячейке таблицы приведены число успешных повторов и число интервалов, "
              "покрывших истину, из 100. Успех требует правильного знака и покрытия.", "",
              "| Карта | 1× | 10× | 100× |", "| --- | ---: | ---: | ---: |"]
    for family, family_label in FAMILIES.items():
        for direction, (label, _) in DIRECTIONS.items():
            groups = summary["cases"][f"{family}_{direction}"]
            cells = " | ".join(f"{row['successes']} / {row['covered']}" for row in groups)
            lines.append(f"| {family_label}, {label.lower()} | {cells} |")
    lines.append("")
    for family, label in FAMILIES.items():
        factor = summary["thresholds"][family]
        result = f"достигнут при {factor}×" if factor is not None else "не достигнут до 100×"
        lines.append(f"- {label}. Порог {REQUIRED} из {TRIALS} для каждого знака {result}.")
    false = [group["false_confident"] for group in summary["cases"]["null"]]
    invalid = sum(group["invalid"] for groups in summary["cases"].values() for group in groups)
    lines += ["", f"Ложные уверенные знаки на нулевой карте по порядку экспозиций — {false[0]}, "
              f"{false[1]} и {false[2]} из 100. Несовместимых или численно неуспешных повторов — {invalid}.",
              "", "Результат характеризует выбранные карты и критерий интервалов с поправкой Бонферрони.",
              "", "[Рисунок](sensitivity.png) · [Все повторы](trials.csv) · [Граничные карты и невязки](noiseless.json) "
              "· [Протокол](protocol.json)", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    figure(root / "sensitivity.png", exact, summary)


def figure(path, exact, summary):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    show_witnesses = any(case["status"] == "both_signs" for card, case in exact.items() if card != "null")
    fig = Figure(figsize=(10.5, 8.8 if show_witnesses else 6.7), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    layout = fig.add_gridspec(3 if show_witnesses else 2, 2,
                              height_ratios=(2, 1, 1.15) if show_witnesses else (2, 1))
    top_left = fig.add_subplot(layout[0, 0])
    bottom_left = fig.add_subplot(layout[1, 0], sharex=top_left)
    axes = ((top_left, bottom_left), (fig.add_subplot(layout[0, 1], sharey=top_left, sharex=top_left),
                                     fig.add_subplot(layout[1, 1], sharey=bottom_left, sharex=top_left)))
    fig.suptitle("Чувствительность 4×4 к контрасту север–юг", fontsize=16)
    witnesses = []
    for index, (family, label) in enumerate(FAMILIES.items()):
        top, bottom = axes[index]
        top.set_title(label, fontsize=11)
        top.tick_params(labelbottom=False)
        top.axhline(0, color="0.45", linewidth=1)
        bottom.axhline(100 * REQUIRED / TRIALS, color="0.45", linewidth=1, linestyle=":")
        for direction, (_, color) in DIRECTIONS.items():
            card = f"{family}_{direction}"
            fit = exact[card]["fits"]["projection_refined_exact"]["interval"]
            if fit is not None:
                for end in fit:
                    top.axhline(end, color=color, linestyle="--", linewidth=1, alpha=0.8)
            groups = summary["cases"][card]
            q = np.array([group["quantiles"] if group["quantiles"] is not None else np.full((3, 2), np.nan)
                          for group in groups])
            for bound in range(2):
                top.fill_between(FACTORS, q[:, 0, bound], q[:, 2, bound], color=color, alpha=0.15)
                top.plot(FACTORS, q[:, 1, bound], "o-", color=color, linewidth=1.3, markersize=3)
            rates = [100 * group["successes"] / group["samples"] for group in groups]
            bottom.plot(FACTORS, rates, color=color, linestyle="-" if direction == "north" else "None",
                        marker="o" if direction == "north" else "x", markersize=6)
        bottom.set(xscale="log", xlim=(0.76, 130), ylim=(-7, 105),
                   yticks=(0, 25, 50, 75, 100), xlabel="Экспозиция")
        bottom.set_xticks(FACTORS, ["1×", "10×", "100×"])
        for ax in (top, bottom):
            ax.grid(axis="y", alpha=0.16)
        ambiguous = next((exact[f"{family}_{direction}"] for direction in DIRECTIONS
                          if exact[f"{family}_{direction}"]["status"] == "both_signs"), None)
        if show_witnesses and ambiguous is not None:
            pair = layout[2, index].subgridspec(1, 2)
            fit = ambiguous["fits"]["projection_refined_exact"]
            for side, (values, contrast) in enumerate(zip(fit["maps"], fit["interval"], strict=True)):
                ax = fig.add_subplot(pair[0, side])
                ax.imshow(values, origin="lower", aspect="auto", cmap="cividis", vmin=0, vmax=1)
                ax.axhline((len(values) - 1) / 2, color="white", alpha=0.7, linewidth=0.7)
                ax.set(xticks=[], yticks=[], xlabel=f"C = {contrast:+.4f}")
                ax.set_title(("Юг допустим", "Север допустим")[side], fontsize=9)
                witnesses.append(ax)
    top_left.set_ylabel("Границы контраста")
    bottom_left.set_ylabel("Успешные повторы, %")
    if witnesses:
        fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="cividis"), ax=witnesses,
                     orientation="vertical", label="Альбедо", fraction=0.025, pad=0.025)
    kinds = [Line2D([], [], color=color, label=label) for label, color in DIRECTIONS.values()]
    kinds += [Line2D([], [], color="0.4", linestyle="--", label="Точные потоки"),
              Line2D([], [], color="0.4", marker="o", label="Медианы и 10–90-й процентили")]
    fig.legend(handles=kinds, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
