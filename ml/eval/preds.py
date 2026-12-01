"""Saved stage predictions, so error analysis can reuse a run without
re-running inference (a 1280 px stage takes ~13 min on the eval set).

`python -m ml.eval <stage> --save-preds` writes them; scoring never reads them,
so reported numbers always come from fresh predictions.
"""

import json
import pickle
from pathlib import Path

from ml.eval.data import CACHE
from ml.eval.stages import Pred

PREDS = CACHE.parent / "preds"


def save(
    split: str, stage: str, git_sha: str, preds: dict[str, dict[int, list[Pred]]]
) -> Path:
    out = PREDS / split / stage
    out.mkdir(parents=True, exist_ok=True)
    for clip, frames in preds.items():
        (out / f"{clip}.pkl").write_bytes(pickle.dumps(frames, protocol=5))
    (out / "meta.json").write_text(
        json.dumps({"git_sha": git_sha, "clips": sorted(preds)})
    )
    return out


def load(split: str, stage: str) -> tuple[str, dict[str, dict[int, list[Pred]]]]:
    """Return (git_sha the predictions came from, clip -> frame -> preds)."""
    out = PREDS / split / stage
    if not (out / "meta.json").exists():
        raise SystemExit(
            f"no saved predictions for {stage} ({split}); run: python -m ml.eval {stage} --split {split} --save-preds"
        )
    meta = json.loads((out / "meta.json").read_text())
    return meta["git_sha"], {
        c: pickle.loads((out / f"{c}.pkl").read_bytes()) for c in meta["clips"]
    }
