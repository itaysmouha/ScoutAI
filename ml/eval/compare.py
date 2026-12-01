"""Compare eval runs from MLflow, for a ticket's "did it beat X?" and its Results comment.

python -m ml.eval.compare coco1280 football1280      # latest run of each, Δ vs the first
python -m ml.eval.compare --history det/mAP          # every run of one metric, oldest first
add --split tune for tuning-set runs, --json for machine-readable output
"""

import argparse
import json
import os

from ml.eval.data import CACHE, SPLITS

MLRUNS = CACHE.parents[1] / "mlruns"


def runs(split: str) -> list[dict]:
    """Every finished eval run on the split, oldest first. Runs from before #splits
    have no split param and count as eval."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{MLRUNS / 'mlflow.db'}")
    df = mlflow.search_runs(experiment_names=["eval"], order_by=["start_time ASC"])
    out = []
    for _, r in df[df.status == "FINISHED"].iterrows():
        if (r.get("params.split") or "eval") != split:
            continue
        out.append(
            {
                "stage": r["params.stage"],
                "git_sha": r["params.git_sha"],
                "date": r["start_time"].strftime("%Y-%m-%d %H:%M"),
                "metrics": {
                    k.removeprefix("metrics."): float(v)
                    for k, v in r.items()
                    if k.startswith("metrics.") and v == v  # v == v drops NaN
                },
            }
        )
    return out


def table(latest: list[dict]) -> str:
    """Markdown table: one column per stage, plus Δ vs the first stage."""
    names = [r["stage"] for r in latest]
    head = ["metric", *names, *(f"Δ {n}" for n in names[1:])]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    metrics = sorted({m for r in latest for m in r["metrics"]})
    for m in metrics:
        vals = [r["metrics"].get(m) for r in latest]
        cells = [f"{v:.3f}" if v is not None else "-" for v in vals]
        base = vals[0]
        deltas = [
            f"{v - base:+.3f}" if v is not None and base is not None else "-"
            for v in vals[1:]
        ]
        lines.append("| " + " | ".join([m, *cells, *deltas]) + " |")
    lines.append(
        "| run | "
        + " | ".join(f"{r['git_sha']} {r['date']}" for r in latest)
        + " |"
        + " |" * len(names[1:])
    )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m ml.eval.compare")
    p.add_argument("stages", nargs="*")
    p.add_argument("--history", metavar="METRIC")
    p.add_argument("--split", choices=SPLITS, default="eval")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if not a.stages and not a.history:
        p.error("name stages to compare, or --history METRIC")
    all_runs = runs(a.split)

    if a.history:
        hist = [
            {
                "date": r["date"],
                "stage": r["stage"],
                "git_sha": r["git_sha"],
                a.history: r["metrics"][a.history],
            }
            for r in all_runs
            if a.history in r["metrics"] and r["stage"] != "oracle"
        ]
        if a.json:
            print(json.dumps(hist, indent=1))
        else:
            for h in hist:
                print(
                    f"{h['date']}  {h['stage']:<16} {h['git_sha']:<16} {h[a.history]:.3f}"
                )
        return

    latest = []
    for s in a.stages:
        mine = [r for r in all_runs if r["stage"] == s]
        if not mine:
            raise SystemExit(
                f"no finished {a.split} run of {s}; run: python -m ml.eval {s} --split {a.split}"
            )
        latest.append(mine[-1])
    print(json.dumps(latest, indent=1) if a.json else table(latest))


if __name__ == "__main__":
    main()
