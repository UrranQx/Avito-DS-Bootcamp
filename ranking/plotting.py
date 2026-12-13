"""Парные сравнения моделей в ноутбуках 08-12."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_intervals(
    intervals: pd.DataFrame,
    daily_differences: pd.DataFrame,
    *,
    separators: tuple[int, ...] = (),
    figsize: tuple[float, float] | None = None,
) -> None:
    """Точки за отдельные дни и парный интервал по всем выдачам."""
    size = figsize or (8.7, max(2.5, 0.52 * len(intervals) + 1.2))
    with plt.rc_context({"axes.unicode_minus": False}):
        _, ax = plt.subplots(figsize=size, layout="constrained")
        y = np.arange(len(intervals))
        center, low, high = (
            intervals[["Разница", "Нижняя граница", "Верхняя граница"]].to_numpy().T
        )
        ax.axvline(0, color="#768592", lw=1, ls="--")
        ax.errorbar(
            center,
            y,
            xerr=[center - low, high - center],
            fmt="o",
            color="#273849",
            lw=1.5,
            capsize=4,
            markersize=5,
            label="Оба дня и 95%-й интервал",
        )
        for day, color, marker in [(3, "#056a82", "^"), (4, "#bf5117", "s")]:
            ax.scatter(
                daily_differences.loc[day, intervals.index],
                y + 0.21,
                marker=marker,
                s=35,
                c=color,
                label=f"День {day}",
            )
        for count in separators:
            ax.axhline(count - 0.45, color="#e1e6e9", lw=1)
        ax.set(yticks=y, yticklabels=intervals.index, xlabel="Изменение NDCG@10")
        ax.set_ylim(len(y) - 0.45, -0.45)
        ax.grid(axis="x", alpha=0.16)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncols=3,
            fontsize=9,
        )
        plt.show()
