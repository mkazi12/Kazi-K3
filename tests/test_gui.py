import json
import io
import threading
import urllib.request
from pathlib import Path

import pytest

from llms_from_scratch.gui import DashboardApp, create_server


def read_json(url):
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read())


def test_checkpoint_paths_are_sanitized_and_confined(tmp_path):
    app = DashboardApp(tmp_path)

    output = app.checkpoint_path("../My model!", for_output=True)

    assert output == tmp_path / "My-model.pt"
    with pytest.raises(ValueError, match="inside the artifacts"):
        app.checkpoint_path(str(Path(tmp_path).parent / "outside.pt"))
    app.shutdown()


def test_large_corpus_is_staged_as_a_file(tmp_path):
    app = DashboardApp(tmp_path)
    content = b"bounded memory corpus\n" * 100

    upload = app.store_corpus_upload(io.BytesIO(content), len(content), "my corpus.txt")
    staged = app.corpus_upload_path(upload["upload_id"])

    assert staged.read_bytes() == content
    assert upload["name"] == "my corpus.txt"
    app.shutdown()


def test_null_upload_id_uses_textarea_corpus(tmp_path, monkeypatch):
    app = DashboardApp(tmp_path)
    monkeypatch.setattr(app.jobs, "submit", lambda kind, task: "text-job")

    job_id = app.start_train(
        {"corpus": "text entered in the textarea", "corpus_upload_id": None}
    )

    assert job_id == "text-job"
    app.shutdown()


def test_dashboard_serves_assets_and_system_api(tmp_path):
    server = create_server("127.0.0.1", 0, artifact_dir=tmp_path, default_device="cpu")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base_url) as response:
            html = response.read().decode("utf-8")
        system = read_json(f"{base_url}/api/system")
        demo = read_json(f"{base_url}/api/demo-corpus")
        request = urllib.request.Request(
            f"{base_url}/api/corpus-upload",
            data=b"streamed corpus contents",
            headers={
                "Content-Type": "application/octet-stream",
                "X-Filename": "large-corpus.txt",
            },
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            upload = json.loads(response.read())

        assert "Kazi K3" in html
        assert 'id="corpus-file-title"' in html
        assert 'id="train-job-icon"' in html
        assert system["device"] == "cpu"
        assert system["runtime_label"] == "CPU"
        assert system["checkpoints"] == []
        assert "KAZI K3 FIELD NOTES" in demo["corpus"]
        assert upload["name"] == "large-corpus.txt"
        assert server.app.corpus_upload_path(upload["upload_id"]).read_bytes() == (
            b"streamed corpus contents"
        )
    finally:
        server.app.shutdown()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
