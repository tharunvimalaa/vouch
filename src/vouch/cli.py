"""`vouch download` fetches the trained model, `vouch serve` runs the app, and `vouch read IMAGE`
prints one decision as JSON."""

import argparse
import json
import logging
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="vouch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    read = commands.add_parser("read")
    read.add_argument("image", type=Path)
    commands.add_parser("download")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from vouch.config import Settings

    settings = Settings()
    if args.command == "download":
        from vouch.download import download_model

        download_model(settings.model_dir)
        return
    if not (settings.model_dir / "policy.json").exists():
        parser.exit(
            1, f"No model in {settings.model_dir}. Run `vouch download`, or `make model`.\n"
        )

    if args.command == "serve":
        import uvicorn

        from vouch.serving.api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return

    from PIL import Image

    from vouch.serving.pipeline import Pipeline
    from vouch.serving.store import Store

    with tempfile.TemporaryDirectory() as folder:  # a one-off read leaves no history
        pipeline = Pipeline(settings, Store(Path(folder)))
        status, result, _ = pipeline.process(Image.open(args.image).convert("RGB"))
    print(
        json.dumps(
            {"status": status, **{k: result[k] for k in ("score", "record", "reasons")}}, indent=2
        )
    )


if __name__ == "__main__":
    main()
