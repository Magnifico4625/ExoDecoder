"""Tables and figures for WASP-43 b spectral robustness."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import wasp43b_robustness_fit as models
from .wasp43b import csv_file


LABELS = {"baseline": "Исходный", "shared_rate": "Общая скорость", "bounded_rate": "До 16 сут⁻¹", "linear": "Линейный"}
STATUSES = {"stable": "устойчив", "sensitive": "чувствителен к обработке",
            "insufficient": "недостаточно данных для физической интерпретации"}
COLORS = ("#344c77", "#ac5642", "#2f7e71", "#80629a")


def figure(*args, **kwargs):
    fig = Figure(figsize=(9, 5), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(*args, **kwargs)


def plots(folder, primary, raw, v1, v2, common, early, summary):
    k = 9
    use = common[0][k]
    origin = primary.time[np.flatnonzero(early)[0]]
    rates = v1[k]["fits"][2]["fixed_rates"][1]
    time = (primary.time-origin)*24
    near = use & (time > -.12) & (time < 1.65)
    fig, axis = figure(2, 1, sharex=True)
    axis[0].plot(time[near], (primary.flux[k, near]-1)*1e6, ".", color="#85909b", markersize=2, label="Eureka v1")
    for (name, label), color in zip(LABELS.items(), COLORS, strict=True):
        prediction = raw[k][name][1]
        fit = prediction[:, 0]*(1+prediction[:, 1])
        axis[0].plot(time[near], (fit[near]-1)*1e6, lw=1.1, color=color, label=label)
        axis[1].plot(time[near], (primary.flux[k, near]-fit[near])/primary.sigma[k, near], ".", markersize=1.7, color=color)
    for panel in axis:
        panel.axvspan(0, (primary.time[early][-1]-origin)*24, alpha=.12, color="#e2af55")
    axis[0].set(title="9,5–10,0 мкм · ранние отложенные интеграции", ylabel="Поток относительно 1, ppm")
    axis[0].legend(ncol=3, fontsize=8)
    axis[1].set(xlabel="Часы после интеграции 800", ylabel="Остаток / σ")
    fig.savefig(folder/"early-forecast.png")

    fig, axis = figure(2, 1, sharex=True)
    base = raw[k]["baseline"][1]
    for (name, label), color in zip(list(LABELS.items())[1:], COLORS[1:], strict=True):
        ds, dp = models.decompose(base, raw[k][name][1])
        axis[0].plot(time[near], ds[near]*1e6, color=color, label=label)
        axis[1].plot(time[near], dp[near]*1e6, color=color)
    axis[0].set(title="Изменение прогноза относительно исходной модели",
                ylabel="Звёздный вклад, ppm")
    axis[0].legend(fontsize=8)
    axis[1].set(xlabel="Часы после интеграции 800", ylabel="Планетный вклад, ppm")
    fig.savefig(folder/"forecast-components.png")

    fig, axis = figure(1, 2)
    rates_sorted = sorted(rates, key=int)
    axis[0].plot([int(r) for r in rates_sorted], [rates[r].get("test_ppm", np.nan) for r in rates_sorted], "o-", color=COLORS[0])
    axis[0].set(xlabel="Скорость экспоненты, сут⁻¹", ylabel="WRMSE фаз 0,4–0,6, ppm")
    for (name, label), color in zip(LABELS.items(), COLORS, strict=True):
        errors = v1[k]["models"][name]["wrmse_ppm"][1][:5]
        axis[1].plot(1+np.arange(5), [val if val is not None else np.nan for val in errors],
                     "o-", label=label, color=color)
    axis[1].set(xlabel="Фазовый блок", ylabel="WRMSE первой гармоники, ppm", xticks=1+np.arange(5))
    axis[1].legend(fontsize=7)
    fig.savefig(folder/"rate-and-fold-error.png")

    fig, axis = figure()
    wave = 5.25+.5*np.arange(11)
    for red, name, color in ((v1, "Eureka v1", COLORS[0]), (v2, "Eureka v2", COLORS[1])):
        night = [row["models"]["baseline"].get("estimates", {}).get("nightside_ppm", np.nan) for row in red]
        axis.plot(wave, night, "o-", label=name, color=color)
    axis.set(title="Ночная яркость на общих интеграциях", xlabel="Длина волны, мкм", ylabel="Fₚ/F★, ppm")
    axis.legend()
    fig.savefig(folder/"reduction-comparison.png")

    fig, axis = figure()
    bars = [summary["null"], *summary["power"].values()]
    names = ["Нулевая", "15°", "30°", "54°", "m = 2"]
    for x, row in enumerate(bars):
        if row["wilson_95"] is not None:
            axis.vlines(x, *row["wilson_95"], lw=2, color=COLORS[0])
            axis.scatter(x, row["rate"], color=COLORS[1], zorder=3)
            axis.text(x, min(.94, row["wilson_95"][1]+.045), f"{row['detected']}/{row['valid']}", ha="center", fontsize=8)
    axis.axhline(.05, color="#8c959f", lw=1)
    axis.set(title="Срабатывания совместного спектрального теста · интервалы Уилсона 95%",
             ylabel="Доля срабатываний", xticks=range(len(names)), xticklabels=names, ylim=(0, 1.04))
    fig.savefig(folder/"synthetic-calibration.png")


def export(folder, primary, alternate, raw, raw2, v1, v2, common, early, status, causes, summary,
           baseline, calibration):
    rows = []
    for k, row in enumerate(status):
        extra = (None, None, None, None)
        if k < len(v1):
            first, second = (variant[k]["models"]["baseline"] for variant in (v1, v2))
            extra = (first["order"], second["order"], first.get("estimates", {}).get("nightside_ppm"),
                     second.get("estimates", {}).get("nightside_ppm"))
        rows.append((k, *row["band_um"], STATUSES[row["status"]], row["calibration"], row["reason"], *extra))
    csv_file(folder/"channels.csv", ("channel", "wave_low_um", "wave_hi_um", "status", "temperature_calibration",
                                    "reason", "v1_order", "v2_order", "v1_night_ppm", "v2_night_ppm"), rows)
    csv_file(folder/"trend-folds.csv", ("reduction", "channel", "fold", "candidate", "order", "rate_per_day",
                                       "status", "train_wrmse_ppm", "held_wrmse_ppm", "early_sse", "rank_ratio"),
             ((red, row["index"], fold, name, order, record.get("rate"), record["status"],
               record.get("train_ppm"), record.get("test_ppm"), record.get("early_sse"), record.get("rank_ratio"))
              for red, group in (("v1", v1), ("v2", v2)) for row in group
              for fold, case in enumerate(row["fits"][:5]) for name, candidates in case.get("variants", {}).items()
              for order, record in enumerate(candidates)))
    plots(folder, primary, raw, v1, v2, common, early, summary)
    target = causes[9]
    checks = baseline[9]
    v1_night = v1[9]["models"]["baseline"]["estimates"]["nightside_ppm"]
    v2_night = v2[9]["models"]["baseline"]["estimates"]["nightside_ppm"]
    lines = ["# WASP‑43 b · устойчивость спектральной реконструкции", "",
             f"В исходной проверке первая гармоника выиграла {checks['win_count']} из 5 блоков. "
             f"WRMSE блока 0,4–0,6 составила {checks['fold_wrmse_ppm'][2][1]:.2f} ppm. "
             f"{checks['early_rows']} ранних отсчётов дали {100*checks['early_share_all']:.2f}% полной "
             f"взвешенной суммы квадратов и {100*checks['early_share_fold']:.2f}% суммы блока.", "",
             f"Одиночные калибровки воспроизвели порядок и ночной уровень в "
             f"{sum(x['matches'] for x in calibration.values())} из {len(calibration)} случаев. "
             f"На общих интеграциях исходный кандидат даёт {v1_night:.0f} ppm для Eureka v1 "
             f"и {v2_night:.0f} ppm для Eureka v2.", "",
             "## Изменение инструментальной модели", "",
             "| Модель | Снижение ранней ошибки в квадрате | Изменение звёздного вклада RMS | Изменение планетного вклада RMS |",
             "| --- | ---: | ---: | ---: |"]
    for row in target.get("candidates", []):
        lines.append(f"| {LABELS[row['variant']]} | {100*row['early_sse_reduction']:.1f}% | "
                     f"{row['stellar_delta_rms_ppm']:.0f} ppm | {row['planet_delta_rms_ppm']:.0f} ppm |")
    supported = [LABELS[row["variant"]] for row in target.get("candidates", []) if row["supported"]]
    lines += ["", f"Критерий поддержанного объяснения прошли {', '.join(supported)}." if supported else
              "Контролируемые сравнения оставляют причину неопределённой по полному критерию.",
              "Разложение относится к прогнозам выбранных моделей. Вывод о физическом механизме в детекторе "
              "потребовал бы отдельного инструментарного подтверждения.", "", "## Синтетическая калибровка", ""]
    null = summary["null"]
    lines.append(f"На сокращённой каденции совместный тест сработал в {null['detected']} из {null['valid']} "
                 f"валидных нулевых серий из {null['requested']} заданных. "
                 "Доверительные интервалы, проверка исходной каденции и мощности сохранены вместе с результатами отдельных серий.")
    counts = {key: sum(row["status"] == key for row in status) for key in STATUSES}
    lines += ["", "## Допуск к температурной калибровке", "",
              *(f"- {label.capitalize()} — {counts[key]}." for key, label in STATUSES.items()),
              "", "Парные интервалы условны по выбранным порядку и скорости полной подгонки. Изменения порядка "
              "отдельно входят в правило статуса. Сопоставление учитывает одинаковые интеграции, веса и обе редукции.",
              "", "[Статусы полос](channels.csv) · [Проверка причин](diagnostics.json) · "
              "[Синтетические проверки](synthetic.json) · [Проверка затмений](baseline.json)", ""]
    (folder/"report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
