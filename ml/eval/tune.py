"""Tune a stage's settings with Optuna on the tuning clips, never the eval clips.

    python -m ml.eval.tune football --fixed imgsz=1280 --param iou=0.4:0.9 --trials 30
    python -m ml.eval.tune football --fixed imgsz=1280 --param iou=0.4:0.9 --trials 1 --clips 1  # smoke test

--param name=lo:hi (float), name=lo:hi:int, or name=a,b,c (choices); --fixed name=value.
The study is saved in mlruns/optuna.db under --study (default: the stage name),
so an interrupted overnight run resumes where it stopped. Every trial is logged
to MLflow's "tune" experiment. Tuning on the eval clips would overfit the
numbers you report, so this only runs on the tune split: report the winner with
`python -m ml.eval <stage>` on the eval split.
"""

import argparse
import os
import subprocess

from ml.eval.data import CACHE, ensure_eval_set
from ml.eval.ground_truth import load_clip
from ml.eval.metrics import evaluate
from ml.eval.stages import TUNABLE

MLRUNS = CACHE.parents[1] / "mlruns"


def number(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


def parse_param(spec: str) -> tuple[str, tuple]:
    """'iou=0.4:0.9' -> ('iou', ('float', 0.4, 0.9)); 'imgsz=960:1600:int' -> int range;
    'augment=true,false' -> ('augment', ('choice', [True, False]))."""
    name, _, rng = spec.partition("=")
    if not name or not rng:
        raise ValueError(
            f"bad --param {spec!r}; use name=lo:hi, name=lo:hi:int or name=a,b"
        )
    if "," in rng:
        return name, ("choice", [number(x) for x in rng.split(",")])
    parts = rng.split(":")
    if len(parts) == 3 and parts[2] == "int":
        return name, ("int", int(parts[0]), int(parts[1]))
    if len(parts) == 2:
        return name, ("float", float(parts[0]), float(parts[1]))
    raise ValueError(f"bad --param {spec!r}")


def suggest(trial, name: str, spec: tuple):
    kind = spec[0]
    if kind == "choice":
        return trial.suggest_categorical(name, spec[1])
    if kind == "int":
        return trial.suggest_int(name, spec[1], spec[2])
    return trial.suggest_float(name, spec[1], spec[2])


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m ml.eval.tune")
    p.add_argument("stage", choices=TUNABLE)
    p.add_argument(
        "--param", action="append", default=[], help="name=lo:hi[:int] or name=a,b,c"
    )
    p.add_argument(
        "--fixed", action="append", default=[], help="name=value, passed every trial"
    )
    p.add_argument("--metric", default="det/mAP")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--study", help="Optuna study name (default: the stage)")
    p.add_argument(
        "--clips", type=int, help="use only the first N tuning clips (smoke test)"
    )
    a = p.parse_args()
    if not a.param:
        p.error("give at least one --param")
    params = dict(parse_param(s) for s in a.param)
    fixed = {k: number(v) for k, _, v in (s.partition("=") for s in a.fixed)}

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    import optuna

    clips = ensure_eval_set("tune")[: a.clips]
    gt = {c.name: load_clip(c) for c in clips}
    git_sha = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLRUNS / 'mlflow.db'}")
    mlflow.set_experiment("tune")
    study = optuna.create_study(
        study_name=a.study or a.stage,
        storage=f"sqlite:///{MLRUNS / 'optuna.db'}",
        direction="maximize",
        load_if_exists=True,
    )

    def objective(trial) -> float:
        chosen = {n: suggest(trial, n, s) for n, s in params.items()}
        preds = {c.name: TUNABLE[a.stage](c, **fixed, **chosen) for c in clips}
        metrics = evaluate(gt, preds)
        with mlflow.start_run(run_name=f"{study.study_name}#{trial.number}"):
            mlflow.log_params(
                {
                    "stage": a.stage,
                    "split": "tune",
                    "clips": ",".join(gt),
                    "git_sha": git_sha,
                }
                | fixed
                | chosen
            )
            mlflow.log_metrics(metrics)
        return metrics[a.metric]

    study.optimize(objective, n_trials=a.trials)
    best = study.best_trial
    print(
        f"\nbest {a.metric} = {best.value:.4f} (trial {best.number} of {len(study.trials)})"
    )
    print("settings:", fixed | best.params)
    print(
        "Next: add a stage with these settings to STAGES and score it on the eval split."
    )


if __name__ == "__main__":
    main()
