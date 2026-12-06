"""Market/News agent: lexicon sentiment over synthetic headlines.

A headline's score is (positive hits - negative hits) / (positive hits
+ negative hits), in [-1, 1]; with no hits the score is 0 and the
label is neutral. Labels use fixed thresholds: score >= 0.34 is
positive, <= -0.34 is negative, anything between is neutral.

The bundled headlines carry the ground-truth label of the template
they were generated from, so the evaluation can measure this
classifier's accuracy instead of assuming it. Mixed templates (a
headline naming both a strength and a weakness) are where the
classifier is expected to lose points, and it does; the measured
accuracy is in results/evaluation.json.
"""

from __future__ import annotations

import re

POSITIVE_WORDS = {
    "beats", "beat", "surge", "surges", "soars", "jumps", "rallies",
    "record", "growth", "grows", "raises", "upgrade", "upgraded",
    "strong", "robust", "expands", "expansion", "wins", "win",
    "approval", "approved", "launches", "demand", "profit", "profits",
    "outperforms", "optimistic", "breakthrough", "partnership",
    "accelerates", "rebound", "recovers", "recovery", "gains",
}

NEGATIVE_WORDS = {
    "misses", "miss", "falls", "fall", "drops", "drop", "plunges",
    "cuts", "cut", "downgrade", "downgraded", "weak", "slumps",
    "slump", "loss", "losses", "lawsuit", "recall", "delays",
    "delay", "warning", "warns", "fraud", "probe", "halts",
    "suspends", "bankruptcy", "defaults", "default", "layoffs",
    "declines", "decline", "shortage", "fine", "penalty", "risk",
    "risks", "concern", "concerns", "slowdown", "disappoints",
}

_TOKEN_RE = re.compile(r"[a-z']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def score_headline(text: str) -> dict:
    tokens = tokenize(text)
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total = pos + neg
    score = (pos - neg) / total if total else 0.0
    if score >= 0.34:
        label = "positive"
    elif score <= -0.34:
        label = "negative"
    else:
        label = "neutral"
    return {"score": score, "label": label, "pos_hits": pos, "neg_hits": neg}


def aggregate_headlines(headlines: list[dict]) -> dict:
    """Aggregate the headlines in a look-back window into one snapshot."""
    if not headlines:
        return {
            "count": 0, "mean_score": 0.0,
            "positive": 0, "negative": 0, "neutral": 0,
        }
    scored = [score_headline(h["headline"]) for h in headlines]
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for s in scored:
        counts[s["label"]] += 1
    return {
        "count": len(headlines),
        "mean_score": sum(s["score"] for s in scored) / len(scored),
        "positive": counts["positive"],
        "negative": counts["negative"],
        "neutral": counts["neutral"],
    }


def classifier_accuracy(headlines: list[dict]) -> dict:
    """Measured accuracy of this lexicon against the bundled labels."""
    if not headlines:
        return {"n": 0, "correct": 0, "accuracy": None}
    correct = sum(
        1 for h in headlines
        if score_headline(h["headline"])["label"] == h["label"]
    )
    return {
        "n": len(headlines),
        "correct": correct,
        "accuracy": correct / len(headlines),
    }
