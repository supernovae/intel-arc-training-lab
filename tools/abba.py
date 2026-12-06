#!/usr/bin/env python3
"""Summarize four measured B70 training windows (stock/candidate/candidate/stock)."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ORDER = ("stock", "candidate", "candidate", "stock")
PINS = {
    "stack", "topology", "initial_state", "batch_stream", "tokenizer",
    "workload", "scope", "eval_protocol",
}
SETUP_PHASES = {"startup", "compile_warmup", "evaluation", "checkpoint"}


def object_at(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def count(value, field):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def real(value, field, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{field} must be {'positive' if positive else 'nonnegative'}")
    return value


def summarize(document):
    """Check comparability of operator-supplied evidence, not its authenticity."""
    document = object_at(document, "receipt")
    if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    change = label(document.get("change"), "change")
    tolerance = real(document.get("max_eval_loss_regression"), "max_eval_loss_regression")
    trials = document.get("trials")
    if not isinstance(trials, list) or len(trials) != len(ORDER):
        raise ValueError("provide four trials in stock/candidate/candidate/stock order")

    reference = None
    configs = {}
    run_ids = set()
    samples = []
    for index, (trial, arm) in enumerate(zip(trials, ORDER), start=1):
        trial = object_at(trial, f"trial {index}")
        if trial.get("arm") != arm:
            raise ValueError(f"trial {index}: expected {arm}")
        run_id = label(trial.get("run_id"), "run_id")
        if run_id in run_ids:
            raise ValueError("run IDs must be distinct")
        run_ids.add(run_id)
        config = label(trial.get("variant"), "variant")
        if configs.setdefault(arm, config) != config:
            raise ValueError(f"trial {index}: variant changed within {arm}")

        pins = object_at(trial.get("pins"), "pins")
        if set(pins) != PINS:
            raise ValueError("pins must contain exactly: " + ", ".join(sorted(PINS)))
        for key, value in pins.items():
            label(value, f"pins.{key}")

        if trial.get("all_ranks_synchronized") is not True:
            raise ValueError(f"trial {index}: synchronize all ranks at both window boundaries")
        window = object_at(trial.get("window"), "window")
        steps = count(window.get("updates"), "window.updates")
        positions = count(window.get("input_positions"), "window.input_positions")
        targets = count(window.get("applied_targets"), "window.applied_targets")
        if targets > positions:
            raise ValueError("applied targets cannot exceed input positions")
        elapsed = real(window.get("elapsed_s"), "window.elapsed_s", positive=True)
        comparable = (pins, steps, positions, targets)
        if reference is None:
            reference = comparable
        elif reference != comparable:
            raise ValueError(f"trial {index}: pins, updates or token counts do not match")
        stages = object_at(trial.get("outside_window_s"), "outside_window_s")
        if set(stages) != SETUP_PHASES:
            raise ValueError("report startup, compile_warmup, evaluation and checkpoint separately")
        for key, value in stages.items():
            if value is not None:
                real(value, f"outside_window_s.{key}")

        rate = targets / elapsed
        real(rate, "calculated targets/s", positive=True)
        samples.append({
            "arm": arm, "run_id": run_id, "elapsed_s": elapsed,
            "applied_targets_per_s": rate,
            "eval_loss": real(trial.get("eval_loss"), "eval_loss"),
            "outside_window_s": stages,
        })

    if configs["stock"] == configs["candidate"]:
        raise ValueError("stock and candidate must name different variants")

    stock = (samples[0], samples[3])
    candidate = (samples[1], samples[2])
    a0, a1 = (s["applied_targets_per_s"] for s in stock)
    a = statistics.median(s["applied_targets_per_s"] for s in stock)
    b = statistics.median(s["applied_targets_per_s"] for s in candidate)
    deltas = [candidate[i]["eval_loss"] - stock[i]["eval_loss"] for i in range(2)]
    return {
        "scope": "synchronized training window; excludes outside_window_s",
        "change": change,
        "trials": samples,
        "stock_median_applied_targets_per_s": a,
        "candidate_median_applied_targets_per_s": b,
        "candidate_to_stock_ratio": b / a,
        "stock_last_vs_first_pct": 100 * (a1 / a0 - 1),
        "paired_eval_loss_deltas": deltas,
        "passes_declared_loss_limit": max(deltas) <= tolerance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        result = summarize(json.loads(args.receipt.read_text(encoding="utf-8")))
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, OverflowError, TypeError, ValueError) as exc:
        parser.exit(1, f"invalid ABBA receipt: {exc}\n")
    return 0 if result["passes_declared_loss_limit"] else 2


if __name__ == "__main__":
    sys.exit(main())
