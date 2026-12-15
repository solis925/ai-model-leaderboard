"""Non-parametric 1/r top-weighted rank consistency engine."""

from __future__ import annotations


def _desc_avg_ranks(scores: dict[str, float]) -> dict[str, float]:
    """Compute descending ranks with average rank on exact ties."""
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[ordered[k][0]] = avg_r
        i = j
    return ranks


def minranks_desc(scores: dict[str, float]) -> dict[str, float]:
    """Compute descending competition ranks (highest rank `i+1` on ties)."""
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        top_r = float(i + 1)
        for k in range(i, j):
            ranks[ordered[k][0]] = top_r
        i = j
    return ranks


def top_weighted_rank_consistency(
    anchor_scores: dict[str, float],
    target_scores: dict[str, float],
    pool: list[str] | None = None,
    *,
    min_common: int = 4,
) -> float | None:
    """Score top-heavy agreement between an anchor item and a target item.

    For each common model m with anchor rank r = p[m], weight w = 1/r and similarity
    s = 1 / (1 + |p[m] - q[m]|). Returns weighted mean in (0, 1], or None when
    fewer than `min_common` models overlap.
    """
    if pool is None:
        common = [m for m in anchor_scores if m in target_scores]
    else:
        common = [m for m in pool if m in anchor_scores and m in target_scores]

    if len(common) < min_common:
        return None

    p_sub = {m: float(anchor_scores[m]) for m in common}
    q_sub = {m: float(target_scores[m]) for m in common}
    rp = _desc_avg_ranks(p_sub)
    rq = _desc_avg_ranks(q_sub)

    num = 0.0
    den = 0.0
    for m in common:
        r = rp[m]
        w = 1.0 / r
        num += w * (1.0 / (1.0 + abs(r - rq[m])))
        den += w
    return num / den if den > 0 else 0.0


def assign_rank_weights(
    anchor_item: str,
    item_scores: dict[str, dict[str, float]],
    dim_items: list[str],
    pool: list[str] | None = None,
    *,
    min_common: int = 4,
) -> dict[str, int]:
    """Rank all items within a dimension by 1/r consistency with `anchor_item` -> N..1 weights."""
    anchor_scores = item_scores.get(anchor_item, {})
    scored: list[tuple[str, float | None]] = []
    for iid in dim_items:
        sc = top_weighted_rank_consistency(
            anchor_scores,
            item_scores.get(iid, {}),
            pool=pool,
            min_common=min_common,
        )
        scored.append((iid, sc))

    scored.sort(key=lambda kv: (-(kv[1] if kv[1] is not None else -1.0), 0 if kv[0] == anchor_item else 1, kv[0]))
    n = len(scored)
    return {iid: n - idx for idx, (iid, _) in enumerate(scored)}


def reorder_weights_by_coverage(
    dim_items: list[str],
    base_weights: dict[str, float],
    observed_scores: dict[str, dict[str, float]],
    n_candidates: int,
) -> dict[str, int]:
    """Reorder integer weights by `w0 * (n_present / N)` into contiguous `1..K` ranks."""
    n_tot = max(1, int(n_candidates))
    ranked: list[tuple[tuple[float, float, str], str]] = []
    for iid in dim_items:
        w0 = float(base_weights.get(iid, 1.0))
        if w0 <= 0 or iid not in observed_scores:
            continue
        n_pres = len(observed_scores[iid])
        ranked.append(((w0 * (n_pres / n_tot), w0, iid), iid))
    ranked.sort(key=lambda kv: kv[0])
    return {iid: idx for idx, (_, iid) in enumerate(ranked, 1)}
