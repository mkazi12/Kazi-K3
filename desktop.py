"""Native desktop shell for the Kazi K3 dashboard."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Sequence

from .gui import create_server


def launch_desktop(
    *,
    width: int = 1280,
    height: int = 820,
    maximized: bool = False,
    debug: bool = False,
    artifact_dir: Path | None = None,
    default_device: str = "auto",
) -> None:
    """Run the local dashboard inside a native operating-system window."""

    try:
        import webview
    except ImportError as error:
        raise RuntimeError(
            'desktop support is not installed; run: python -m pip install -e ".[desktop]"'
        ) from error

    if width < 900 or height < 600:
        raise ValueError("desktop window must be at least 900×600")

    server = create_server(
        "127.0.0.1",
        0,
        artifact_dir=artifact_dir,
        default_device=default_device,
    )
    server_thread = threading.Thread(
        target=server.serve_forever,
        name="kazi-k3-desktop-server",
        daemon=True,
    )
    server_thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"

    webview.settings["ALLOW_DOWNLOADS"] = False
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    webview.create_window(
        "Kazi K3",
        url=url,
        width=width,
        height=height,
        min_size=(900, 600),
        resizable=True,
        maximized=maximized,
        background_color="#03111c",
        text_select=True,
    )
    try:
        webview.start(debug=debug, private_mode=True)
    finally:
        server.app.shutdown()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kazi-k3",
        description="Launch Kazi K3 as a native desktop application.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=820)
    parser.add_argument("--maximized", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--debug", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        launch_desktop(
            width=args.width,
            height=args.height,
            maximized=args.maximized,
            debug=args.debug,
            artifact_dir=args.artifacts,
            default_device=args.device,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
