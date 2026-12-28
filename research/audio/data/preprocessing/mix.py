"""Build duration-balanced schedules without copying audio."""

import argparse
import collections
import csv
import json
import random
from pathlib import Path


def mix(root, hours, ratio, seed, labels=None, strict=False):
    rng = random.Random(seed)
    overrides = {}
    if labels:
        with labels.open() as f:
            for r in csv.DictReader(f):
                if r["class"] not in ["cs", "mono", "skip"]:
                    raise ValueError(r)
                overrides[r["pcm_sha256"]] = r["class"]
    groups = {"cs": [], "mono": []}
    bysource = collections.Counter()
    with (root / "train.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            key = r["pcm_sha256"]
            kind = overrides.pop(key, None)
            if kind is None:
                if strict:
                    continue
                kind = "cs" if r["mixed_script"] else "mono"
            if kind == "skip":
                continue
            groups[kind].append((r["duration"], line))
            bysource[(kind, r["bucket"])] += r["duration"]
    if overrides:
        raise ValueError("Labels contain unknown or non-training hashes")
    if hours <= 0:
        raise ValueError("Positive hours required")
    weights = {"1:1": 0.5, "2:3": 0.4, "1:2": 1 / 3}
    fraction = weights[ratio]
    stats = {}
    chosen = []
    for kind, rows in groups.items():
        if not rows:
            raise ValueError(
                "No examples for " + kind + ". Check labels and source coverage."
            )
        target = round(hours * 3600 * (fraction if kind == "cs" else 1 - fraction), 6)
        seen = 0
        while seen < target:
            rng.shuffle(rows)
            for dur, line in rows:
                chosen.append(line)
                seen += dur
                if seen >= target:
                    break
        unique = sum(dur for dur, _ in rows)
        stats[kind] = {
            "pool_hours": unique / 3600,
            "scheduled_hours": seen / 3600,
            "passes": seen / unique,
            "pool_by_source_hours": {
                s: v / 3600 for (c, s), v in bysource.items() if c == kind
            },
        }
    rng.shuffle(chosen)
    tag = (
        ("strict" if strict else "proxy")
        + "-"
        + ratio.replace(":", "to")
        + "-"
        + str(seed)
    )
    out = root / (tag + ".jsonl")
    with out.open("w") as f:
        f.writelines(chosen)
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(out, json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--ratio", choices=["1:1", "2:3", "1:2"], default="2:3")
    p.add_argument("--hours", type=float, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--labels", type=Path)
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    mix(a.directory, a.hours, a.ratio, a.seed, a.labels, a.strict)
