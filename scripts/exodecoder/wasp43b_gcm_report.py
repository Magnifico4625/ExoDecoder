"""Deterministic tables, plots and interpretation for the GCM comparison."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from . import wasp43b_gcm_data as data


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else v)
                             for k, v in row.items()})


def display_points(obs, reduction, mask, residual=None):
    time, phase = obs.time[mask], (obs.angle[mask]/360) % 1
    sigma = obs.sigma[reduction, mask]
    yy = obs.values[reduction, mask] if residual is None else residual[mask]
    bins = np.floor((time-time[0])*96).astype(int)
    # Split across secondary/transit gaps and the wrap even within a 15-minute window.
    cut = (np.diff(bins) != 0) | (np.diff(time) > .01) | (np.abs(np.diff(phase)) > .5)
    ids = np.r_[0, np.cumsum(cut)]
    w = sigma**-2
    masses = np.bincount(ids, weights=w)
    return (np.bincount(ids, weights=w*phase)/masses, np.bincount(ids, weights=w*yy)/masses,
            1/np.sqrt(masses))


def contact_shading(axis, obs):
    guard = obs.receipt["primary_outer_halfwidth_phase"] + obs.duration/2
    for left, right in ((0, guard), (.5-guard, .5+guard), (1-guard, 1)):
        axis.axvspan(left, right, color="#b9aaa0", alpha=.21, lw=0, zorder=0)


def figures(folder, bank, phase_plot, rendered_plot, obs, predicted, ranking):
    shown = [i for i, row in enumerate(bank) if row["phase_compatible"]]
    active = {g["model"] for g in bank if g["phase_compatible"]}
    leaders = ranking["primary"]["closest_set"] or ranking["primary"]["best_by_score"]
    colors = {False: "#b45131", True: "#2c638b"}
    inks = ("#111724", "#376065", "#8e4b54")
    matplotlib.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                                 "axes.facecolor": "#fbfbf9", "savefig.facecolor": "white"})
    fig, axis = plt.subplots(figsize=(10.6, 5.3), layout="constrained")
    contact_shading(axis, obs)
    for i in shown:
        model = bank[i]
        axis.plot(phase_plot, rendered_plot[i], lw=.9, alpha=.34, color=colors[model["cloudy"]])
    for cloud, label in ((False, "Без облаков"), (True, "С облаками")):
        if any(bank[i]["cloudy"] == cloud for i in shown):
            axis.plot([], [], lw=2, color=colors[cloud], label=label)
    for label, color in zip(leaders, inks):
        i = next(i for i, row in enumerate(bank) if row["model"] == label)
        axis.plot(phase_plot, rendered_plot[i], lw=1.5, color=color, label=label)
    phase, flux, error = display_points(obs, 0, obs.safe & obs.native[0])
    axis.errorbar(phase, flux, yerr=error, color="#18171a", fmt=".", ms=5, elinewidth=.65, alpha=.8, label="Eureka v1, 15 мин")
    axis.set(title="WASP-43 b · фазовые кривые 5–10,5 мкм", xlabel="Орбитальная фаза от транзита", ylabel="Fp/F★, ppm", xlim=(0, 1))
    axis.xaxis.set_major_locator(MultipleLocator(.125))
    axis.grid(alpha=.22)
    axis.legend(loc="lower center", bbox_to_anchor=(.5, -.26), ncols=5, frameon=False, fontsize=9)
    fig.savefig(folder/"phase-curves.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    for i, (name, axis) in enumerate(zip(data.REDUCTIONS, axes.ravel(), strict=True)):
        contact_shading(axis, obs)
        for leader, color in zip(leaders, inks):
            fo = next(k for k, row in enumerate(bank) if row["model"] == leader)
            delta = obs.values[i]-predicted[fo]
            phase, value, error = display_points(obs, i, obs.common, delta)
            axis.errorbar(phase, value, yerr=error, fmt=".", ms=4, elinewidth=.6, color=color, label=leader, alpha=.8)
        axis.axhline(0, color="#919798", lw=.8)
        axis.grid(alpha=.24)
        axis.set(title=name, xlim=(0, 1))
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Орбитальная фаза")
    fig.supylabel("Наблюдение − модель, ppm")
    fig.suptitle("Фазовые остатки на общем наборе эпох")
    fig.savefig(folder/"phase-residuals.png", dpi=155)
    plt.close(fig)

    markers = dict(zip(data.METHODS, ("o", "s", "^", "D", "P"), strict=True))
    fig, axis = plt.subplots(figsize=(9.4, 5.5), layout="constrained")
    for model in bank:
        if model["model"] in active:
            axis.scatter(model["peak_east_degrees"], model["amplitude_ppm"], marker=markers[model["family"]],
                         s=48 if model["model"] in leaders else 34, color=colors[model["cloudy"]],
                         edgecolors="#182428" if model["model"] in leaders else "none", alpha=.85)
            if model["model"] in leaders:
                axis.annotate(model["model"], (model["peak_east_degrees"], model["amplitude_ppm"]),
                              xytext=(5, 6), textcoords="offset points", fontsize=9)
    for name, marker in markers.items():
        axis.scatter([], [], marker=marker, color="#34363b", s=34, label=name)
    axis.set(title="Амплитуда и смещение максимума опубликованных GCM",
             xlabel="Смещение максимума к востоку, °", ylabel="Амплитуда max−min, ppm")
    axis.grid(alpha=.2)
    family_legend = axis.legend(frameon=False, ncols=2, loc="upper right", fontsize=9)
    axis.add_artist(family_legend)
    handles = [axis.scatter([], [], color=colors[key], label=label) for key, label in ((False, "Без облаков"), (True, "С облаками"))]
    axis.legend(handles=handles, frameon=False, loc="lower right", fontsize=9)
    fig.savefig(folder/"amplitude-offset.png", dpi=155)
    plt.close(fig)


def visual_constraints(folder, cloud_results):
    evidence = any(row["interpretation"] == "matched_family_cloud_configuration" and row["robust_night_gain"]
                   for row in cloud_results)
    observation = "поддержан наблюдениями"
    modeled = "поддержан атмосферным моделированием"
    weak = "слабо ограничен"
    art = "остаётся художественным предположением"
    rows = [
        ("A, B и C", "Контраст дня и ночи в 5–10,5 мкм", observation,
         "Четыре редукции одной орбиты. В следующем научном кадре показывать диск и фазу, сохраняя наблюдаемое отношение потоков."),
        ("A, B и C", "Восточное смещение дискового максимума", observation,
         "Опубликованная широкополосная фазовая кривая. Положение локального горячего пятна ограничено слабее."),
        ("A", "Прозрачная ночь", weak,
         "Прозрачный сценарий служит сравнительным контролем. Применимость проверяется ночными остатками конкретного GCM."),
        ("A", "Цвет, дымка и рисунок полос", art, "Архив содержит средний ИК-сигнал диска. Сохранять визуальные параметры как художественные."),
        ("B", "Повышенная ночная ИК-непрозрачность", modeled if evidence else weak,
         "Опора определяется сопоставимыми облачно-безоблачными парами. Материалы следующей сцены должны явно указывать источник предположения."),
        ("B", "Химический состав, размер частиц и давление", weak,
         "Параметры взяты из запусков моделей. Сохранять диапазоны и различия семейств. Давление нельзя автоматически переводить в высоту слоя сцены."),
        ("B", "RGB-цвет, пятна, видимая оптическая толщина", art, "Размещать и подписывать как выбранные параметры видимого рендера."),
        ("C", "Неоднородность и направленные детали", weak,
         "Фазовая кривая ограничивает крупномасштабную дисковую модуляцию. Структура отдельных широт и потоков требует дополнительной опоры."),
        ("C", "Число, размеры и расположение вихрей", art, "Процедурный рисунок допустим для иллюстрации динамики."),
    ]
    text = ["# Физические ограничения для Blender", "",
            "Фотометрический допуск ExoDecoder к собственной температурной калибровке остаётся закрытым для трёх проверенных полос. "
            "Публикуемые GCM и их температуры относятся к моделям авторов.", "",
            "| Сценарий | Параметр | Статус | Опора и применение |", "| --- | --- | --- | --- |"]
    text += [f"| {a} | {b} | {c} | {d} |" for a,b,c,d in rows]
    text += ["", "Физическая проверка сцен требует расчёта их собственного спектрального излучения при зарегистрированных фазах и отклике MIRI. "
             "Перечисленные параметры ограничивают следующий дизайн. [Дизайн A/B/C](../../openspec/changes/wasp43b-atmospheric-visualization/design.md) · "
             "[Метрики фазовой кривой](phase_metrics.csv) · [Облачные пары](cloud_pairs.json) · "
             f"[Bell et al., рисунки 2 и 3]({data.PAPER}#Fig2)", ""]
    (folder/"blender_constraints.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


def report(folder, model_bank, evaluations, ranking, cloud, spectrum, obs, secondary):
    published = ranking["primary"]
    closest = published["closest_set"] if published["interval_support"] else None
    name = published["best_by_score"][0]
    best = published["metrics"][name]
    line = dict((item["model"], item) for item in model_bank)[name]
    lines = ["# WASP‑43 b · сравнение опубликованных GCM", "",
             f"Один оборот, 5–10,5 мкм. В основной выборке Eureka v1 {published['epoch_count']} эпох, "
             f"на общей маске четырёх редукций {obs.receipt['common_count']} эпох. "
             "Транзит, затмения и контактные экспозиции исключены.", "",
             f"Минимальная взвешенная RMSE среди архивных кривых у `{name}` ({line['family']}) и составляет {best['wrmse_ppm']:.1f} ppm. "
             f"Ближайшая группа по одновременным интервалам — {', '.join(closest or []) or 'интервальная опора недостаточна'}. "
             "Эта группа характеризует относительное согласие среди фиксированных кривых. Абсолютное согласие из ранга не следует.", "",
             "| Редукция на общей маске | Минимальная WRMSE, ppm | Модель с минимальной ошибкой | Ближайшая группа |",
             "| --- | ---: | --- | --- |"]
    for red in data.REDUCTIONS:
        key = f"common/{red}/0.030"
        result = evaluations[key].metrics
        first = result["best_by_score"][0]
        lines.append(f"| {red} | {result['metrics'][first]['wrmse_ppm']:.1f} | {first} | "
                     f"{', '.join(result['closest_set'] or []) or 'интервальная опора недостаточна'} |")
    overlap = ", ".join(ranking["stable_closest_set"]) or "пусто"
    extended = ", ".join(ranking["stable_including_sensitivity"]) or "пусто"
    references = [x["model"] for x in model_bank if x["table_extrema_status"] == "archive_table_difference"]
    clouds = [x for x in cloud if x["interpretation"] == "matched_family_cloud_configuration" and x["robust_night_gain"]]
    cloud_families = sorted(set(x["family"] for x in clouds))
    covered = sum(x["covered_by_native_samples"] for x in spectrum["bands"])
    lines += ["", f"Пересечение ближайших групп для основной Eureka v1 и всех общих редукций при трёх длинах блока — {overlap}. "
              f"С добавлением биннинга, интерполяции, ширины контактной маски и общего смещения шкалы из проверки затмений пересечение — {extended}. "
              "Совпадение или различие редукций отражает обработку одной орбиты. На рисунках показаны формальные погрешности 15‑минутных точек. Ранжирование учитывает временную корреляцию блоками.", "",
              f"Сопоставление экстремумов с Extended Data Table 1 выявило превышение допусков у {len(references)} кривых. "
              "Данные таблицы приведены как проверочные ориентиры. Ранжирование относится к непосредственно архивным кривым.", "",
              f"Устойчивое уменьшение ночной взвешенной ошибки в зарегистрированных облачных конфигурациях найдено в {len(clouds)} "
              f"парах семейств {', '.join(cloud_families) or 'без устойчивого парного выигрыша'}. "
              "Часть пар использует общий безоблачный контроль. Размер и состав частиц не выводятся из этой частоты.", "",
              f"На четырёх фазах выполнено {len(spectrum['bands'])} проверок спектральных бинов, {covered} покрыты исходными узлами. "
              "Для абсолютного Fp/F★ отсутствует подтверждённая комбинация звёздного спектра, отклика и радиусной нормировки. "
              "Наблюдаемые спектры и архивные модельные температуры имеют раздельное происхождение.", "",
              f"Собственная широкополосная реконструкция оценена вторично на {secondary['epochs']} общих отсчётах. "
              "Спектральный и широкополосный наборы относятся к тем же наблюдениям. Собственный фотометрический допуск к температурной калибровке не изменился.", "",
              "[Каталог](models.csv) · [Парные интервалы](ranking.json) · [Остатки и метрики](phase_metrics.csv) · "
              "[Облачные пары](cloud_pairs.json) · [Спектральный аудит](spectral_coverage.csv) · [Нулевой уровень](eclipse_zero.json) · "
              "[Остатки у контактов](contact_residuals.csv) · "
              "[Blender A/B/C](blender_constraints.md) · [Bell et al.]({})".format(data.PAPER), ""]
    (folder/"report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
