"""Графики для исследования диалогов."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter, ScalarFormatter


def plot_role_distribution(summary: pd.DataFrame) -> Figure:
    """Показать доли реплик покупателя и продавца по выборкам."""
    buyer = summary["Реплик покупателя"]
    seller = summary["Реплик продавца"]
    buyer_share = buyer / (buyer + seller)
    seller_share = seller / (buyer + seller)

    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")

    buyer_bars = ax.barh(
        summary["Выборка"],
        buyer_share,
        height=0.52,
        color="#1D4ED8",
        label="Покупатель",
    )
    seller_bars = ax.barh(
        summary["Выборка"],
        seller_share,
        left=buyer_share,
        height=0.52,
        color="#0F766E",
        label="Продавец",
    )

    for bars, shares in [(buyer_bars, buyer_share), (seller_bars, seller_share)]:
        labels = [f"{share:.1%}".replace(".", ",") for share in shares]
        ax.bar_label(bars, labels=labels, label_type="center", color="white", fontweight="bold")

    ax.set_title("Доли реплик покупателя и продавца", loc="left", fontweight="bold")
    ax.set_xlabel("Доля всех реплик в выборке")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, frameon=False)

    return fig


def plot_length_distribution(data: pd.DataFrame, *, value: str, group: str, title: str) -> Figure:
    """Показать накопленную долю диалогов по длине."""
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    colors = ["#1D4ED8", "#0F766E", "#B45309", "#7E22CE"]

    for index, (label, frame) in enumerate(data.groupby(group, sort=False)):
        lengths = np.sort(frame[value].to_numpy())
        share = np.arange(1, len(lengths) + 1) / len(lengths)
        ax.step(
            lengths,
            share,
            where="post",
            label=label,
            color=colors[index % len(colors)],
            linewidth=2,
        )

    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(f"{value} в диалоге · логарифмическая шкала")
    ax.set_ylabel("Доля диалогов не длиннее указанного значения")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    return fig


def plot_split_overlaps(overlaps: pd.DataFrame) -> Figure:
    """Показать точные пересечения между парами выборок."""
    columns = ["Общие ID", "Общие переписки"]
    values = overlaps[columns].to_numpy()
    color_max = max(1, int(values.max()))

    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    ax.imshow(values, cmap="Blues", vmin=0, vmax=color_max, aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(overlaps)), overlaps["Пара выборок"])
    ax.xaxis.tick_top()
    ax.set_title("Точные пересечения между выборками", loc="left", fontweight="bold", pad=14)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for row, counts in enumerate(values):
        for col, count in enumerate(counts):
            ax.text(
                col,
                row,
                str(count),
                ha="center",
                va="center",
                fontweight="bold",
                color="white" if count > color_max / 2 else "#172554",
            )

    return fig


def plot_price_share(summary: pd.DataFrame, vertical_names: dict[str, str]) -> Figure:
    """Сравнить долю диалогов с ценой в train и val."""
    shares = (
        summary.pivot(index="vertical", columns="split", values="price_pct")
        .loc[:, ["train", "val"]]
        .sort_values("train")
        .rename(index=vertical_names)
    )

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    shares.rename(columns={"train": "Обучающая", "val": "Валидационная"}).plot.barh(
        ax=ax, color=["#1D4ED8", "#0F766E"], width=0.7
    )

    for bars in ax.containers:
        labels = [f"{bar.get_width():.1f}%".replace(".", ",") for bar in bars]
        ax.bar_label(bars, labels=labels, padding=4)

    ax.set_title("Доля диалогов с размеченной ценой", loc="left", fontweight="bold")
    ax.set_xlabel("Доля внутри вертикали")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    return fig


def plot_vertical_shares(shares: pd.DataFrame) -> Figure:
    """Сравнить доли вертикалей внутри каждой выборки."""
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    shares.plot.barh(ax=ax, color=["#1D4ED8", "#0F766E", "#B45309"], width=0.75)

    for bars in ax.containers:
        labels = [f"{bar.get_width():.1%}".replace(".", ",") for bar in bars]
        ax.bar_label(bars, labels=labels, padding=4)

    ax.set_title("Распределение диалогов по вертикалям", loc="left", fontweight="bold")
    ax.set_xlabel("Доля от всех диалогов в выборке")
    ax.set_ylabel("")
    ax.set_xlim(0, shares.max().max() * 1.2)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    return fig


def plot_price_share_by_length(shares: pd.DataFrame) -> Figure:
    """Сравнить доли диалогов с ценой по числу реплик внутри каждой вертикали."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True, layout="constrained")

    for ax, (vertical, group) in zip(
        axes.flat, shares.groupby(level="Вертикаль", sort=False), strict=True
    ):
        group.droplevel("Вертикаль").plot.bar(
            ax=ax, color=["#1D4ED8", "#0F766E"], width=0.72, legend=False, rot=0
        )
        ax.set_title(vertical, loc="left", fontweight="bold")
        ax.set_xlabel("Число реплик" if ax.get_subplotspec().is_last_row() else "")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylim(0, shares.max().max() * 1.1)
    fig.suptitle("Доля диалогов с ценой в зависимости от длины", fontweight="bold")
    fig.supylabel("Доля диалогов с ценой")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_price_formats(rates: pd.DataFrame) -> Figure:
    """Показать доли обозначений цены по вертикалям на общей цветовой шкале."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, layout="constrained")
    color_max = rates.max().max()
    column_labels = rates.columns.str.replace(" или ", " / ").str.replace(" / ", " /\n", n=1)

    for ax, (split, split_label) in zip(
        axes, (("train", "Обучающая"), ("val", "Валидационная")), strict=True
    ):
        group = rates.loc[split].drop(index="Все")
        values = group.to_numpy(dtype=float)
        heatmap = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=color_max, aspect="auto")
        ax.set_title(split_label, loc="left", fontweight="bold")
        ax.set_xticks(range(len(group.columns)), column_labels, fontsize=9)
        ax.set_yticks(range(len(group.index)), group.index)
        ax.set_xticks(np.arange(0.5, len(group.columns) - 0.5), minor=True)
        ax.set_yticks(np.arange(0.5, len(group.index) - 0.5), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)

        for (row, col), value in np.ndenumerate(values):
            ax.text(
                col,
                row,
                f"{value:.1f}%".replace(".", ","),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value > 0.65 * color_max else "#172554",
            )

    fig.suptitle("Как записаны цены в разных вертикалях", fontweight="bold")
    fig.colorbar(
        heatmap, ax=axes, fraction=0.04, pad=0.02, format=PercentFormatter(xmax=100, decimals=0)
    )
    return fig


def plot_missing_price_locations(summary: pd.DataFrame) -> Figure:
    """Разложить случаи без совпадения у покупателя по месту эталона."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, sharey=True, layout="constrained")
    columns = {"seller_only": "Только у продавца", "absent": "Нет ни в одной реплике"}

    for ax, (split, split_label) in zip(
        axes, (("train", "Обучающая"), ("val", "Валидационная")), strict=True
    ):
        frame = summary.loc[split].drop(index="Все")[list(columns)].rename(columns=columns)
        frame.plot.barh(ax=ax, stacked=True, color=["#0F766E", "#B45309"], width=0.58, legend=False)

        for bars in ax.containers:
            labels = [str(int(bar.get_width())) if bar.get_width() else "" for bar in bars]
            ax.bar_label(bars, labels=labels, label_type="center", color="white", fontweight="bold")

        ax.set_title(split_label, loc="left", fontweight="bold")
        ax.set_xlabel("Диалогов")
        ax.set_ylabel("")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].invert_yaxis()
    fig.suptitle("Когда эталон не найден у покупателя", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_oracle_recall(rates: pd.DataFrame) -> Figure:
    """Сравнить покрытие эталонов регулярками на валидации."""
    fig, ax = plt.subplots(figsize=(9, 5.1), layout="constrained")
    rates.loc["val"].rename(index={"Все": "Все вертикали"}).plot.barh(
        ax=ax, color=["#94A3B8", "#1D4ED8", "#0F766E"], width=0.78
    )
    for bars in ax.containers:
        labels = [f"{bar.get_width():.1f}%".replace(".", ",") for bar in bars]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=9)

    ax.set_title("Покрытие эталонов регулярками на валидации", loc="left", fontweight="bold")
    ax.set_xlabel("Доля эталонных цен, найденных среди кандидатов")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    return fig


def plot_none_by_candidate_count(rates: pd.DataFrame, sizes: pd.DataFrame) -> Figure:
    """Показать долю NONE и число диалогов по группам кандидатов."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True, layout="constrained")

    for ax, (split, label) in zip(
        axes, (("train", "Обучающая"), ("val", "Валидационная")), strict=True
    ):
        group = rates.loc[split]
        values = group.to_numpy(dtype=float)
        group_sizes = sizes.loc[split].to_numpy(dtype=int)
        heatmap = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xticks(range(len(group.columns)), group.columns)
        ax.set_yticks(range(len(group.index)), group.index)
        ax.set_xticks(np.arange(0.5, len(group.columns) - 0.5), minor=True)
        ax.set_yticks(np.arange(0.5, len(group.index) - 0.5), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.3)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)

        for (row, col), value in np.ndenumerate(values):
            size = group_sizes[row, col]
            label_text = f"{value:.1f}%\n(n={size})".replace(".", ",") if size else "—"
            ax.text(
                col,
                row,
                label_text,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if size and value >= 60 else "#172554",
            )

    fig.suptitle("Доля NONE по числу найденных мест", fontweight="bold")
    fig.supxlabel("Найденных мест в репликах покупателя")
    fig.colorbar(
        heatmap, ax=axes, fraction=0.04, pad=0.02, format=PercentFormatter(xmax=100, decimals=0)
    )
    return fig


def plot_candidate_windows(summary: pd.DataFrame) -> Figure:
    """Сравнить покрытие и объём кандидатов после ограничения окна реплик."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    measures = [
        ("Покрытие, %", "Какую долю эталонов находим"),
        ("Кандидатов сохранено, %", "Какую долю кандидатов сохраняем"),
    ]

    for ax, (measure, title) in zip(axes, measures, strict=True):
        for split, label, color in (
            ("train", "Обучающая", "#1D4ED8"),
            ("val", "Валидационная", "#0F766E"),
        ):
            series = summary.loc[split, measure]
            ticks = np.arange(len(series))
            ax.plot(ticks, series, marker="o", color=color, linewidth=2, label=label)
            ax.set_xticks(ticks, series.index)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Последних реплик покупателя")
        ax.set_ylim(0, 104)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Что теряем, если обрезать начало диалога", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_candidate_context_rates(
    rates: pd.DataFrame, *, title: str = "Как часто кандидат совпадает с эталоном"
) -> Figure:
    """Сравнить долю точных кандидатов по группам в train и val."""
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    rates.rename(columns={"train": "Обучающая", "val": "Валидационная"}).plot.barh(
        ax=ax, color=["#1D4ED8", "#0F766E"], width=0.65
    )
    for bars in ax.containers:
        labels = [f"{bar.get_width():.1f}%".replace(".", ",") for bar in bars]
        ax.bar_label(bars, labels=labels, padding=4)

    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Доля точных совпадений среди кандидатов")
    ax.set_ylabel("")
    ax.set_xlim(0, min(100, rates.max().max() * 1.22))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    return fig


def plot_seller_filters(rates: pd.DataFrame) -> Figure:
    """Сравнить сохранённые кандидаты и покрытие после фильтрации."""
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    rates.plot.barh(ax=ax, color=["#94A3B8", "#0F766E"], width=0.65)

    for bars in ax.containers:
        labels = [f"{bar.get_width():.1f}%".replace(".", ",") for bar in bars]
        ax.bar_label(bars, labels=labels, padding=4)

    ax.set_title("Что теряют фильтры по репликам продавца на val", loc="left", fontweight="bold")
    ax.set_xlabel("Доля, %")
    ax.set_ylabel("")
    ax.set_xlim(0, 110)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    return fig


def plot_word_price_tradeoff(
    coverage: pd.DataFrame, candidate_growth: pd.DataFrame, hit_labels: pd.DataFrame
) -> Figure:
    """Показать покрытие словесных цен и прирост числа кандидатов."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True, layout="constrained")
    panels = (
        (coverage, "Покрытие эталонов без цифр"),
        (candidate_growth, "Прирост числа кандидатов"),
    )
    for ax, (values, title) in zip(axes, panels, strict=True):
        values.rename(columns={"train": "Обучающая", "val": "Валидационная"}).plot.barh(
            ax=ax, color=["#1D4ED8", "#0F766E"], width=0.65, legend=False
        )
        for split, bars in zip(values.columns, ax.containers, strict=True):
            if ax is axes[0]:
                labels = hit_labels[split].tolist()
            else:
                labels = [f"{bar.get_width():.1f}%".replace(".", ",") for bar in bars]
            ax.bar_label(bars, labels=labels, padding=4, fontsize=9)

        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].set_xlim(0, 113)
    axes[0].set_xticks(range(0, 101, 20))
    axes[1].set_xlim(0, max(1, candidate_growth.max().max() * 1.23))
    axes[0].invert_yaxis()
    fig.suptitle("Что даёт поиск цен словами", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_rule_comparison(scores: pd.DataFrame) -> Figure:
    """Сравнить Macro-F1 правил выбора для разных генераторов."""
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    scores.astype(float).plot.barh(
        ax=ax, width=0.76, color=["#1D4ED8", "#0F766E", "#B45309", "#7E22CE"]
    )
    for bars in ax.containers:
        labels = [f"{bar.get_width():.3f}".replace(".", ",") for bar in bars]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=9)

    ax.set_title("Macro-F1 простых правил на валидации", loc="left", fontweight="bold")
    ax.set_xlabel("Macro-F1")
    ax.set_ylabel("")
    ax.set_xlim(0, min(1, float(scores.max().max()) * 1.15))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    return fig


def plot_prediction_errors(
    counts: pd.DataFrame, *, title: str = "Ошибки выбранного по train правила на val"
) -> Figure:
    """Разложить ошибки выбранного правила на непересекающиеся группы."""
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    counts.astype(int).plot.barh(
        ax=ax, stacked=True, width=0.66, color=["#B45309", "#1D4ED8", "#0F766E", "#7E22CE"]
    )
    for bars in ax.containers:
        labels = [str(int(bar.get_width())) if bar.get_width() >= 12 else "" for bar in bars]
        ax.bar_label(bars, labels=labels, label_type="center", color="white", fontsize=9)

    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Число диалогов")
    ax.set_ylabel("")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    return fig


def plot_threshold_curve(curve: pd.Series, threshold: float) -> Figure:
    """Показать изменение Macro-F1 при выборе общего порога."""
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    selected_score = curve.loc[threshold]
    ax.plot(curve.index, curve, color="#1D4ED8", linewidth=2.4)
    ax.axvline(threshold, color="#0F766E", linestyle="--", alpha=0.8)
    ax.scatter(threshold, selected_score, color="#0F766E", zorder=3)
    ax.annotate(
        f"Порог {threshold:.3f} · Macro-F1 {selected_score:.4f}".replace(".", ","),
        xy=(threshold, selected_score),
        xytext=(12, 12),
        textcoords="offset points",
        color="#0F766E",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, selected_score * 1.18),
        xlabel="Порог для возврата цены",
        ylabel="Macro-F1",
    )
    ax.set_title("Подбор порога по внефолдовым предсказаниям", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_validation_f1(scores: pd.DataFrame, *, title: str) -> Figure:
    """Сравнить посимвольные F1 моделей по вертикалям."""
    fig, ax = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    scores.astype(float).plot.barh(ax=ax, color=["#1D4ED8", "#0F766E", "#B45309"], width=0.74)
    for bars in ax.containers:
        labels = [f"{bar.get_width():.3f}".replace(".", ",") for bar in bars]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=9)

    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Посимвольный F1 на val")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    return fig


def plot_vertical_thresholds(
    curves: pd.DataFrame, global_threshold: float, *, title: str
) -> Figure:
    """Показать F1 при разных порогах для каждой вертикали."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), sharex=True, sharey=True, layout="constrained")

    for ax, vertical in zip(axes.flat, curves.columns, strict=True):
        curve = curves[vertical]
        threshold = curve.idxmax()
        ax.plot(curve.index, curve, linewidth=2, color="#1D4ED8")
        ax.axvline(global_threshold, color="#64748B", linestyle="--", label="Общий порог")
        ax.scatter(
            threshold, curve.loc[threshold], color="#0F766E", zorder=3, label="Порог вертикали"
        )
        ax.annotate(
            f"{threshold:.3f}".replace(".", ","),
            xy=(threshold, curve.loc[threshold]),
            xytext=(8, 7),
            textcoords="offset points",
            color="#0F766E",
        )
        ax.set_title(vertical, loc="left", fontweight="bold")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Порог")

    fig.supylabel("F1 на внефолдовых предсказаниях")
    fig.suptitle(title, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_f1_delta(delta: pd.Series, *, title: str) -> Figure:
    """Показать изменение посимвольного F1 по вертикалям."""
    delta = delta.astype(float)
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    colors = ["#0F766E" if value >= 0 else "#B45309" for value in delta]
    bars = ax.barh(delta.index, delta.to_numpy(), color=colors, height=0.55)
    labels = [f"{value:+.3f}".replace(".", ",") for value in delta]
    ax.bar_label(bars, labels=labels, padding=4)
    span = max(0.01, delta.abs().max())
    ax.set_xlim(min(0, delta.min()) - 0.24 * span, max(0, delta.max()) + 0.24 * span)
    ax.axvline(0, color="#64748B", linewidth=1)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Разница F1 на val")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return fig


def plot_runner_up_penalty(scores: pd.DataFrame, selected_penalty: float) -> Figure:
    """Показать Macro-F1 для разных штрафов за второй ответ."""
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")

    for column, label, color in (
        ("Macro-F1 OOF", "Внефолдовые предсказания train", "#1D4ED8"),
        ("Macro-F1 на val", "Валидационная выборка", "#0F766E"),
    ):
        ax.plot(scores.index, scores[column], marker="o", linewidth=2, color=color, label=label)
    ax.axvline(selected_penalty, color="#64748B", linestyle="--", label="Выбор на train")
    ax.set_title("Как штраф за второй ответ влияет на Macro-F1", loc="left", fontweight="bold")
    ax.set_xlabel("Вес оценки второго кандидата")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(scores.index, [f"{value:g}".replace(".", ",") for value in scores.index])
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    return fig


def plot_ranking_audit(summary: pd.DataFrame) -> Figure:
    """Сопоставить частоту ошибок с эффектом их гипотетического исправления."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True, layout="constrained")
    counts = summary["Диалогов"]
    effects = summary["Прирост Macro-F1, п. п."]

    frequency = axes[0].barh(summary.index, counts, color="#1D4ED8", height=0.56)
    axes[0].bar_label(frequency, padding=4, fmt="%.0f")
    axes[0].set_title("Сколько раз встретилась ошибка", loc="left", fontweight="bold")
    axes[0].set_xlim(0, counts.max() * 1.17)
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_xlabel("Диалогов")
    axes[0].invert_yaxis()

    impact = axes[1].barh(summary.index, effects, color="#0F766E", height=0.56)
    effect_labels = [f"+{value:.2f}".replace(".", ",") for value in effects]
    axes[1].bar_label(impact, labels=effect_labels, padding=4)
    axes[1].set_title("Если исправить всю группу", loc="left", fontweight="bold")
    axes[1].set_xlim(0, effects.max() * 1.24)
    axes[1].set_xlabel("Прирост Macro-F1, п. п.")

    for ax in axes:
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    fig.suptitle("Где текстовый baseline выбирает другой кандидат", fontweight="bold")
    return fig


def plot_extraction_error_rates(rates: pd.DataFrame) -> Figure:
    """Показать долю потерь на каждом этапе среди диалогов с ценой."""
    fig, ax = plt.subplots(figsize=(9.2, 4.2), layout="constrained")
    rates.plot.barh(ax=ax, stacked=True, color=["#B45309", "#1D4ED8", "#0F766E"])
    ax.set_title("Где теряются ответы с ценой", loc="left", fontweight="bold")
    ax.set_xlabel("Доля диалогов с размеченной ценой")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    return fig
