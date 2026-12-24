"""Train every variant in configs/train.yaml, tracking runs in MLflow."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import mlflow
import yaml

from vouch.config import Settings
from vouch.data.io import load_processed
from vouch.models.train import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--only", nargs="*", help="variant names to run")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    settings = Settings()
    spec = yaml.safe_load(args.config.read_text())
    docs, splits = load_processed(settings.data_dir)
    fit = [docs[i] for i in splits["fit"]]
    dev = [docs[i] for i in splits["dev"]]

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{settings.artifacts_dir / 'mlflow.db'}")
    mlflow.set_experiment("vouch-extractor")
    for name, overrides in spec["variants"].items():
        if args.only and name not in args.only:
            continue
        for seed in args.seeds if args.seeds is not None else spec["seeds"]:
            out = settings.artifacts_dir / "runs" / f"{name}-{seed}"
            if (out / "vouch.json").exists():
                logging.info("skip %s: already trained", out.name)
                continue
            config = TrainConfig(name=name, seed=seed, **{**spec["defaults"], **overrides})
            with mlflow.start_run(run_name=out.name):
                mlflow.log_params(asdict(config))
                metrics = train(config, fit, dev, out)
                mlflow.log_metrics(metrics)
                for row in json.loads((out / "history.json").read_text()):
                    mlflow.log_metric("loss", row["loss"], step=row["epoch"])
                    mlflow.log_metric("dev_f1", row["dev_f1"], step=row["epoch"])
            (out / "metrics.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    main()
