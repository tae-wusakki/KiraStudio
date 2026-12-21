from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="KiraStudio lightweight Web Console")
    parser.add_argument("--pack", default="packs/demo_sample", help="Pack directory path")
    parser.add_argument("--script", default=None, help="Optional default YAML script path")
    parser.add_argument("--settings", default="configs/settings.yaml", help="Settings YAML path")
    parser.add_argument("--base-dir", default=".", help="Repository root directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    args = parser.parse_args()

    app = create_app(
        pack_dir=Path(args.pack),
        script_path=args.script,
        settings_path=args.settings,
        base_dir=args.base_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
