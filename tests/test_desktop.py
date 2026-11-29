import sys
import types

from llms_from_scratch.desktop import build_parser, launch_desktop


def test_desktop_parser_supports_native_window_options():
    args = build_parser().parse_args(["--width", "1100", "--height", "700", "--maximized"])

    assert args.width == 1100
    assert args.height == 700
    assert args.maximized is True


def test_desktop_shell_starts_local_server_and_native_window(tmp_path, monkeypatch):
    observed = {}
    fake_webview = types.ModuleType("webview")
    fake_webview.settings = {}

    def create_window(title, **options):
        observed["title"] = title
        observed["options"] = options

    def start(**options):
        observed["start"] = options

    fake_webview.create_window = create_window
    fake_webview.start = start
    monkeypatch.setitem(sys.modules, "webview", fake_webview)

    launch_desktop(
        width=1100,
        height=700,
        artifact_dir=tmp_path,
        default_device="cpu",
    )

    assert observed["title"] == "Kazi K3"
    assert observed["options"]["url"].startswith("http://127.0.0.1:")
    assert observed["options"]["background_color"] == "#03111c"
    assert observed["start"] == {"debug": False, "private_mode": True}
