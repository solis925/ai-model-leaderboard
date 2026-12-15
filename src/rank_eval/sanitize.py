"""Anti-contamination data governance filters for heterogeneous evaluation feeds."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BLOCKED_MARKERS: tuple[str, ...] = (
    "preview",
    "beta",
    "experimental",
    "canary",
    "staging",
    "gray",
    "contributor",
    "灰度",
    "灰測",
    "灰测",
    "預覽",
    "预览",
    "內測",
    "内测",
)


@dataclass(frozen=True)
class SanitizeConfig:
    """Rules controlling contamination interception before scoring."""

    hidden_ids: frozenset[str] = field(default_factory=frozenset)
    blocked_markers: tuple[str, ...] = DEFAULT_BLOCKED_MARKERS
    block_doubtful: bool = True
    prefer_non_provisional: bool = True
    tier_priority: tuple[str, ...] = ("max", "xhigh", "persistent", "high", "medium", "low")


@dataclass(frozen=True)
class DroppedRecord:
    """Structured audit entry for a rejected evaluation record."""

    model: str
    item: str
    reason: str


def has_blocked_marker(text: str, markers: tuple[str, ...]) -> str | None:
    """Return the first blocked marker matched case-insensitively, or None."""
    low = (text or "").strip().lower()
    for marker in markers:
        if marker.lower() in low:
            return marker
    return None


def filter_records(
    records: list[dict[str, Any]],
    cfg: SanitizeConfig | None = None,
) -> tuple[list[dict[str, Any]], list[DroppedRecord]]:
    """Filter out hidden, blocked-marker, doubtful, and non-finite records."""
    cfg = cfg or SanitizeConfig()
    kept: list[dict[str, Any]] = []
    dropped: list[DroppedRecord] = []

    for rec in records:
        model = str(rec.get("model", "")).strip()
        model_id = str(rec.get("model_id", model)).strip()
        item = str(rec.get("item", "")).strip()
        score = rec.get("score")

        if not model or not item:
            dropped.append(DroppedRecord(model or "<empty>", item or "<empty>", "missing_key"))
            continue

        if model_id in cfg.hidden_ids or model in cfg.hidden_ids:
            dropped.append(DroppedRecord(model, item, "hidden_id"))
            continue

        marker = has_blocked_marker(model, cfg.blocked_markers) or has_blocked_marker(
            model_id, cfg.blocked_markers
        )
        if marker:
            dropped.append(DroppedRecord(model, item, f"blocked_marker:{marker}"))
            continue

        if cfg.block_doubtful and bool(rec.get("doubtful")):
            dropped.append(DroppedRecord(model, item, "doubtful"))
            continue

        if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
            dropped.append(DroppedRecord(model, item, "invalid_score"))
            continue

        kept.append(dict(rec))

    return kept, dropped


def select_preferred_tier(
    records: list[dict[str, Any]],
    cfg: SanitizeConfig | None = None,
) -> dict[tuple[str, str], float]:
    """Collapse multi-effort/multi-tier entries per (item, model) deterministically.

    Prefers non-provisional rows over provisional rows when configured, then follows
    tier_priority, breaking remaining ties by highest sample count (`games`).
    """
    cfg = cfg or SanitizeConfig()
    tier_rank = {t.lower(): idx for idx, t in enumerate(cfg.tier_priority)}

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["item"]), str(rec["model"]))
        grouped.setdefault(key, []).append(rec)

    selected: dict[tuple[str, str], float] = {}
    for key, cands in grouped.items():
        best = min(
            cands,
            key=lambda r: (
                1 if (cfg.prefer_non_provisional and bool(r.get("provisional"))) else 0,
                tier_rank.get(str(r.get("tier", "default")).lower(), len(tier_rank)),
                -(int(r.get("games") or 0)),
                -float(r["score"]),
            ),
        )
        selected[key] = float(best["score"])
    return selected
