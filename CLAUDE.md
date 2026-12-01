# ScoutAI

Upload a football match video and get per-team and per-player metrics plus a marked-up video. It's a learning project: depth in computer vision comes first, and deploying is optional.

## Layout

- `frontend/`: React + Vite + TypeScript.
- `services/api/`: FastAPI. `services/worker/`: the SQS-polling worker; `pipeline.py` runs the analysis.
- `ml/data/`: dataset tools. `ml/eval/`: the eval harness.
- `infra/`: Terraform for S3, DynamoDB, SQS and IAM in eu-central-1. The state is local (`infra/terraform.tfstate`) and gitignored, so losing it means importing every resource by hand.

## Commands

The CI jobs in `.github/workflows/ci.yml` run these checks, so run the ones your change touches before a PR:

- **Python lint:** `ruff check .`. Ruff is pinned to 0.15.12 in `services/api/requirements-dev.txt`. Newer versions turn on many more rules by default, so don't upgrade it as a side effect.
- **API and worker tests:** `pytest`.
- **ML tests:** `pytest ml`. They have their own CI job because MLflow and TrackEval are heavy. Keep ML tests under `ml/`, out of the root `pytest.ini` testpaths.
- **Worker imports:** `cd services/worker && python -c "import worker"`, with the dummy env vars from CI. Add every new worker import to `services/worker/requirements.txt`, because CI installs only that file.
- **Frontend:** `cd frontend && npm run lint && npx tsc --noEmit -p tsconfig.json && npx tsc --noEmit -p tsconfig.node.json && npm run build`. The build is `vite build`, which doesn't type-check, so CI runs `tsc` for both tsconfigs separately.
- **Run locally:** `make install`, then `make api`, `make worker` and `make web`. The README's "Run locally" section has the one-time AWS setup.

## Eval harness

- **Score a stage:** `AWS_PROFILE=scoutai-app S3_BUCKET=scoutai-itaysmouha-media python -m ml.eval <stage>`.
- **Add a stage:** register it in `STAGES` in `ml/eval/stages.py`.
- **Eval set:** 6 SoccerNet GSR test clips. It caches in `.cache/eval/`, and once `.cache/eval/.complete` exists later runs need no AWS credentials.
- **Results:** each run logs to MLflow SQLite at `mlruns/mlflow.db`. Browse them with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## AWS

- Run anything that touches AWS with `AWS_PROFILE=scoutai-app`, a role that can only reach ScoutAI's resources. The default profile is an admin IAM user, for Terraform only.
- Credentials come from `aws login`. boto3 needs `botocore[crt]` to use them. When they expire, ask the user to run `aws login` again.
- A $5/month budget alert is set. Ask before creating anything that bills by the hour, such as GPU instances, NAT gateways or always-on services.

## Data and training

- Train on free Kaggle or Colab T4 GPUs and upload the trained weights to S3 under `models/`.
- **Data sources:** SoccerNet and SoccerTrack v2.
  - SoccerNet: GSR-2025 for broadcast detection, tracking and teams, and Calibration-2023 for the pitch.
  - SoccerTrack v2 (CC BY 4.0, Hugging Face `atomscott/soccertrack-v2`, gated): full matches from a fixed panoramic camera, with full-match labels (see #79). It's 145 GB, so stream it rather than downloading it all.
- **Excluded data:** the DFL Kaggle data and the Roboflow football datasets, on licence grounds (see #21).
- **Keep training data out of the eval set:** the GSR eval clips come from test games 7, 8 and 11, so train on other games only. For SoccerTrack v2, M7 and M9 are test and M2 and M10 are validation, so train on M1, M3–M6 and M8 only.

## Workflow

- Tickets are issues on the "ScoutAI Roadmap" board (github.com/users/itaysmouha/projects/2). Each one lists its prerequisites under `### Depends on`.
- Branch from `origin/main` with a short kebab-case name and no prefix, e.g. `eval-harness`.
- PR titles read `<what it does> (#N)`. The body starts with `Closes #N.` so merging moves the ticket to Done.
- ML tickets record their numbers in MLflow and post the eval report on the issue.
- Claude writes the code and Itay reviews PRs when needed. So each PR body says which approach was taken and why, and what to check.
