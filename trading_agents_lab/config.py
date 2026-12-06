"""Configuration for trading-research-agents-lab.

One JSON file (config.json in the repository root by default) plus
command-line overrides. Every number the committee uses comes from
here, so changing the config and re-running is the supported way to
run the same machinery under different conditions: different symbols,
different debate length, different decision thresholds, different
paper capital.

The defaults are the conditions under which the published evaluation
in results/ was measured. They were fixed before that evaluation ran.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULT_CONFIG: dict = {
    "universe": ["ACME", "BLZE", "CRBN", "DRFT"],
    "data": {
        "prices_dir": "data/prices",
        "headlines": "data/headlines.json",
        "seed": 20261206,
    },
    "committee": {
        "agents": {
            "quant": True,
            "news": True,
            "bull": True,
            "bear": True,
            "risk": True,
        },
        "debate_rounds": 2,
    },
    "indicators": {
        "sma_fast": 50,
        "sma_slow": 200,
        "rsi_period": 14,
        "vol_window": 20,
        "momentum_days": 60,
        "drawdown_days": 252,
    },
    "thresholds": {
        "buy": 1.5,
        "sell": -1.5,
        "rsi_overbought": 70.0,
        "rsi_oversold": 30.0,
        "hold_band": 0.03,
    },
    "risk": {
        "base_position_fraction": 0.25,
        "max_position_fraction": 0.40,
        "min_position_fraction": 0.05,
        "vol_target": 0.20,
        "stop_drawdown": 0.15,
        "extreme_vol": 0.50,
        "deep_drawdown": -0.30,
    },
    "portfolio": {
        "initial_capital": 1000000.0,
        "decision_interval_days": 20,
    },
    "evaluation": {
        "eval_days": 504,
        "horizon_days": 20,
    },
    "costs": {
        # Charged on the value of every trade, buys and sells alike,
        # for every strategy. 0.1% per side is a round proxy for
        # commission plus spread/slippage on liquid listed equities;
        # real costs vary by broker and instrument. The evaluation
        # reports results with this rate and with zero cost.
        "rate_per_trade": 0.001,
    },
    "random_forest": {
        # Deliberately small: the judged sample is about a hundred
        # decisions, and a large forest would mostly memorise the
        # one synthetic history. Fixed before the first run.
        "n_trees": 25,
        "max_depth": 4,
        "min_samples_leaf": 5,
        "features_per_split": 3,
        "min_train_samples": 40,
        "seed": 20261207,
    },
    "real_model": {
        "enabled": False,
        "model": "claude-haiku-4-5",
        "max_tokens": 700,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def validate_config(cfg: dict) -> None:
    """Raise ValueError on a config the committee cannot run with."""
    if not cfg["universe"]:
        raise ValueError("universe must name at least one symbol")
    agents = cfg["committee"]["agents"]
    if not agents.get("bull") and not agents.get("bear"):
        raise ValueError("at least one of the bull / bear agents must be enabled")
    if cfg["committee"]["debate_rounds"] < 1:
        raise ValueError("debate_rounds must be >= 1")
    th = cfg["thresholds"]
    if not th["buy"] > 0 or not th["sell"] < 0:
        raise ValueError("thresholds.buy must be > 0 and thresholds.sell < 0")
    risk = cfg["risk"]
    if not (0 < risk["min_position_fraction"] <= risk["base_position_fraction"]
            <= risk["max_position_fraction"] <= 1.0):
        raise ValueError(
            "risk fractions must satisfy 0 < min <= base <= max <= 1")
    if cfg["portfolio"]["initial_capital"] <= 0:
        raise ValueError("portfolio.initial_capital must be > 0")
    if cfg["portfolio"]["decision_interval_days"] < 1:
        raise ValueError("portfolio.decision_interval_days must be >= 1")
    ev = cfg["evaluation"]
    if ev["eval_days"] < 60 or ev["horizon_days"] < 1:
        raise ValueError("evaluation.eval_days must be >= 60 and horizon_days >= 1")
    ind = cfg["indicators"]
    if ind["sma_fast"] >= ind["sma_slow"]:
        raise ValueError("indicators.sma_fast must be < sma_slow")
    costs = cfg["costs"]
    if not 0.0 <= costs["rate_per_trade"] < 0.1:
        raise ValueError("costs.rate_per_trade must be in [0, 0.1)")
    rf = cfg["random_forest"]
    if rf["n_trees"] < 1 or rf["max_depth"] < 1 \
            or rf["min_samples_leaf"] < 1 or rf["features_per_split"] < 1:
        raise ValueError(
            "random_forest sizes (n_trees, max_depth, min_samples_leaf, "
            "features_per_split) must be >= 1")
    if rf["min_train_samples"] < 10:
        raise ValueError("random_forest.min_train_samples must be >= 10")


def load_config(path: str | Path | None = None,
                overrides: dict | None = None) -> dict:
    """Defaults, then the JSON file (if any), then CLI-style overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        p = Path(path)
        if p.exists():
            cfg = _merge(cfg, json.loads(p.read_text(encoding="utf-8")))
    if overrides:
        cfg = _merge(cfg, overrides)
    validate_config(cfg)
    return cfg
