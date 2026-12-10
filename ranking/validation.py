import numpy as np
import pandas as pd


VALIDATION_DAYS = (3, 4)
TOP_K = 10
DISCOUNTS = 1 / np.log2(np.arange(TOP_K) + 2)


def split_by_day(rows, day):
    train = rows.loc[rows["day"] < day]
    valid = rows.loc[rows["day"] == day]
    return train, valid


def ideal_dcg(rows):
    counts = (
        pd.DataFrame(
            {"contact": rows["target"].eq(3), "action": rows["target"].gt(0)}
        )
        .groupby(rows["search_id"], sort=False)
        .sum()
    )
    cumulative = np.r_[0, DISCOUNTS.cumsum()]
    # Each contact contributes one action plus two extra units of gain.
    contacts = counts["contact"].clip(upper=TOP_K)
    actions = counts["action"].clip(upper=TOP_K)
    return pd.Series(2 * cumulative[contacts] + cumulative[actions], index=counts.index)


def metrics_by_search(rows, scores):
    scores = np.asarray(scores)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per row")

    ideal = ideal_dcg(rows)
    ideal = ideal.loc[ideal.gt(0)]
    active = rows["search_id"].isin(ideal.index)
    ranked = rows.loc[active, ["search_id", "item_id", "target"]].copy()
    ranked["score"] = scores[active.to_numpy()]
    ranked = ranked.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    positions = ranked.groupby("search_id", sort=False).cumcount()
    top = ranked.loc[positions.lt(TOP_K)].copy()
    top["gain"] = top["target"] * DISCOUNTS[positions.loc[top.index].to_numpy()]
    top["contact"] = top["target"].eq(3)

    totals = top.groupby("search_id", sort=False)[["gain", "contact"]].sum()
    contacts = ranked["target"].eq(3).groupby(ranked["search_id"], sort=False).sum()
    return pd.DataFrame(
        {
            "ndcg": totals["gain"] / ideal,
            "contacts_at_10": totals["contact"],
            "contacts": contacts,
        }
    )


def summarize(metrics):
    contacts = metrics["contacts"].sum()
    return {
        "searches": len(metrics),
        "ndcg_at_10": metrics["ndcg"].mean(),
        "contact_recall_at_10": metrics["contacts_at_10"].sum() / contacts if contacts else np.nan,
    }
