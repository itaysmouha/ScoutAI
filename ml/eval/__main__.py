"""Score a pipeline stage on the eval set and log the run to a local MLflow (#23).

Usage, from the repo root (the first run downloads ~1.2 GB into .cache/eval/):
    pip install -r ml/requirements.txt
    AWS_PROFILE=scoutai-app S3_BUCKET=scoutai-itaysmouha-media python -m ml.eval oracle

Browse past runs:
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

import argparse
import subprocess

import mlflow

from ml.eval.data import CACHE, ensure_eval_set
from ml.eval.ground_truth import load_clip
from ml.eval.metrics import evaluate, format_report
from ml.eval.stages import STAGES

MLRUNS = CACHE.parents[1] / "mlruns"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.eval")
    parser.add_argument("stage", choices=STAGES)
    stage = parser.parse_args().stage

    clips = ensure_eval_set()
    gt = {c.name: load_clip(c) for c in clips}
    preds = {c.name: STAGES[stage](c) for c in clips}
    metrics = evaluate(gt, preds)
    git_sha = subprocess.run(
        ["git", "describe", "--always", "--dirty"],  # "-dirty": uncommitted changes
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    report = format_report(stage, list(gt), git_sha, metrics)
    print(report)

    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLRUNS / 'mlflow.db'}")
    mlflow.set_experiment("eval")
    with mlflow.start_run(run_name=stage):
        mlflow.log_params({"stage": stage, "clips": ",".join(gt), "git_sha": git_sha})
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "report.md")


if __name__ == "__main__":
    main()
