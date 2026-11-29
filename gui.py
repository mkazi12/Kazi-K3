"""Local web dashboard for Kazi K3.

The dashboard deliberately uses Python's standard-library HTTP server so the
GUI adds no runtime dependency beyond the project's existing PyTorch install.
It binds to localhost by default and runs expensive work in background jobs.
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
import threading
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import BinaryIO, Callable
from urllib.parse import unquote, urlparse

import torch

from .lab import (
    ModelConfig,
    TrainConfig,
    benchmark_model,
    generate_text,
    load_checkpoint,
    model_summary,
    resolve_device,
    save_checkpoint,
    train_model,
    train_model_from_file,
)


MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_CORPUS_BYTES = 2 * 1024 * 1024 * 1024
CHECKPOINT_NAME = re.compile(r"[^a-zA-Z0-9._-]+")


class JobStore:
    """Thread-safe state and execution for long-running dashboard operations."""

    def __init__(self, workers: int = 2):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kazi-k3")

    def submit(self, kind: str, task: Callable[[Callable[..., None]], dict]) -> str:
        job_id = uuid.uuid4().hex
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id,
                "kind": kind,
                "status": "queued",
                "progress": 0.0,
                "message": "Waiting to start",
            }

        def update(**changes) -> None:
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id].update(changes)

        def run() -> None:
            update(status="running", message="Running")
            try:
                result = task(update)
                update(status="complete", progress=1.0, message="Complete", result=result)
            except Exception as error:  # The API converts task failures into structured state.
                update(status="failed", message=str(error), error=type(error).__name__)

        self._executor.submit(run)
        return job_id

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class DashboardApp:
    def __init__(self, artifact_dir: Path, default_device: str = "auto"):
        self.artifact_dir = artifact_dir.resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.default_device = default_device
        self.jobs = JobStore()
        self._upload_lock = threading.Lock()
        self._uploads: dict[str, Path] = {}
        self._upload_dir = self.artifact_dir / ".kazi_uploads" / uuid.uuid4().hex
        self._upload_dir.mkdir(parents=True, exist_ok=True)

    def store_corpus_upload(self, source: BinaryIO, length: int, filename: str) -> dict:
        if length < 1 or length > MAX_CORPUS_BYTES:
            raise ValueError("corpus file is empty or exceeds the 2 GB limit")
        upload_id = uuid.uuid4().hex
        destination = self._upload_dir / f"{upload_id}.txt"
        remaining = length
        try:
            with destination.open("wb") as output:
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("corpus upload ended before all bytes were received")
                    output.write(chunk)
                    remaining -= len(chunk)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        with self._upload_lock:
            self._uploads[upload_id] = destination
        return {
            "upload_id": upload_id,
            "name": Path(filename).name or "corpus.txt",
            "size_bytes": length,
        }

    def corpus_upload_path(self, upload_id: str) -> Path:
        with self._upload_lock:
            path = self._uploads.get(upload_id)
        if path is None or not path.is_file():
            raise ValueError("the staged corpus is missing; select the file again")
        return path

    def release_corpus_upload(self, upload_id: str) -> None:
        with self._upload_lock:
            path = self._uploads.pop(upload_id, None)
        if path is not None:
            path.unlink(missing_ok=True)

    def shutdown(self) -> None:
        self.jobs.shutdown()
        shutil.rmtree(self._upload_dir, ignore_errors=True)

    def checkpoint_path(self, value: str, *, for_output: bool = False) -> Path:
        if for_output:
            name = CHECKPOINT_NAME.sub("-", Path(value).stem).strip(".-") or "tiny-gpt"
            candidate = self.artifact_dir / f"{name}.pt"
        else:
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = self.artifact_dir / candidate.name
        resolved = candidate.resolve()
        if self.artifact_dir not in resolved.parents or resolved.suffix.lower() != ".pt":
            raise ValueError("checkpoint must be a .pt file inside the artifacts directory")
        return resolved

    def list_checkpoints(self) -> list[dict]:
        return [
            {
                "name": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "modified": path.stat().st_mtime,
            }
            for path in sorted(self.artifact_dir.glob("*.pt"), key=lambda item: item.stat().st_mtime, reverse=True)
        ]

    def system_info(self) -> dict:
        device = resolve_device(self.default_device)
        automatic_fallback = self.default_device == "auto" and device.type == "cpu"
        return {
            "device": str(device),
            "device_mode": self.default_device,
            "runtime_label": "CPU · AUTO FALLBACK" if automatic_fallback else str(device).upper(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_build": torch.version.cuda,
            "artifact_dir": str(self.artifact_dir),
            "checkpoints": self.list_checkpoints(),
        }

    def start_train(self, data: dict) -> str:
        raw_upload_id = data.get("corpus_upload_id")
        upload_id = str(raw_upload_id).strip() if raw_upload_id else ""
        corpus_path = self.corpus_upload_path(upload_id) if upload_id else None
        corpus = str(data.get("corpus", "")) if corpus_path is None else ""
        if corpus_path is None and not corpus.strip():
            raise ValueError("paste a corpus or load the included demo corpus")
        model_config = ModelConfig(
            context_length=int(data.get("context_length", 64)),
            embedding_dim=int(data.get("embedding_dim", 64)),
            num_heads=int(data.get("num_heads", 4)),
            num_layers=int(data.get("num_layers", 2)),
            dropout=float(data.get("dropout", 0.1)),
        )
        train_config = TrainConfig(
            steps=int(data.get("steps", 100)),
            batch_size=int(data.get("batch_size", 16)),
            learning_rate=float(data.get("learning_rate", 3e-4)),
            eval_interval=int(data.get("eval_interval", 10)),
            eval_batches=int(data.get("eval_batches", 3)),
            seed=int(data.get("seed", 42)),
        )
        output = self.checkpoint_path(str(data.get("name", "tiny-gpt")), for_output=True)
        requested_device = str(data.get("device", self.default_device))

        def task(update: Callable[..., None]) -> dict:
            device = resolve_device(requested_device)

            def progress(metrics: dict[str, float | int]) -> None:
                step = int(metrics["step"])
                update(
                    progress=step / train_config.steps,
                    message=f"Step {step} of {train_config.steps}",
                    metrics=metrics,
                )

            if corpus_path is not None:
                update(message="Indexing file-backed corpus")
                model, tokenizer, history = train_model_from_file(
                    corpus_path, model_config, train_config, device, progress
                )
            else:
                model, tokenizer, history = train_model(
                    corpus, model_config, train_config, device, progress
                )
            save_checkpoint(output, model, tokenizer, model_config, train_config, history)
            result = model_summary(model, tokenizer)
            result.update(
                {
                    "checkpoint": str(output),
                    "device": str(device),
                    "history": history,
                    "model_config": asdict(model_config),
                }
            )
            if upload_id:
                self.release_corpus_upload(upload_id)
            return result

        return self.jobs.submit("train", task)

    def start_generate(self, data: dict) -> str:
        checkpoint = self.checkpoint_path(str(data.get("checkpoint", "")))
        prompt = str(data.get("prompt", ""))
        requested_device = str(data.get("device", self.default_device))

        def task(update: Callable[..., None]) -> dict:
            update(progress=0.15, message="Loading checkpoint")
            device = resolve_device(requested_device)
            model, tokenizer, _ = load_checkpoint(checkpoint, device)
            update(progress=0.45, message="Generating tokens")
            text = generate_text(
                model,
                tokenizer,
                prompt,
                int(data.get("max_new_tokens", 40)),
                device,
                use_cache=bool(data.get("use_cache", True)),
                temperature=float(data.get("temperature", 0.8)),
                top_k=int(data["top_k"]) if data.get("top_k") not in (None, "") else None,
                seed=int(data.get("seed", 42)),
            )
            return {"text": text, "device": str(device), "characters": len(text)}

        return self.jobs.submit("generate", task)

    def start_benchmark(self, data: dict) -> str:
        checkpoint = self.checkpoint_path(str(data.get("checkpoint", "")))
        requested_device = str(data.get("device", self.default_device))

        def task(update: Callable[..., None]) -> dict:
            update(progress=0.1, message="Loading checkpoint")
            device = resolve_device(requested_device)
            model, _, _ = load_checkpoint(checkpoint, device)
            update(progress=0.3, message="Warming up and measuring both decoders")
            return benchmark_model(
                model,
                device,
                prompt_length=int(data.get("prompt_length", 32)),
                max_new_tokens=int(data.get("max_new_tokens", 16)),
                repeats=int(data.get("repeats", 5)),
                warmups=int(data.get("warmups", 1)),
                seed=int(data.get("seed", 42)),
            )

        return self.jobs.submit("benchmark", task)


def create_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    *,
    artifact_dir: Path | None = None,
    default_device: str = "auto",
) -> ThreadingHTTPServer:
    app = DashboardApp(artifact_dir or Path.cwd() / "artifacts", default_device)
    asset_root = files("llms_from_scratch.web")

    class Handler(BaseHTTPRequestHandler):
        server_version = "KaziK3/0.1"

        def log_message(self, format: str, *args) -> None:
            return

        def send_json(self, payload: dict | list, status: HTTPStatus = HTTPStatus.OK) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError("request body is empty or too large")
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise ValueError("request body must be a JSON object")
            return value

        def send_asset(self, name: str) -> None:
            if name not in {"index.html", "styles.css", "app.js"}:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content = asset_root.joinpath(name).read_bytes()
            mime_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            path = unquote(urlparse(self.path).path)
            try:
                if path == "/":
                    self.send_asset("index.html")
                elif path in {"/styles.css", "/app.js"}:
                    self.send_asset(path[1:])
                elif path == "/api/system":
                    self.send_json(app.system_info())
                elif path == "/api/checkpoints":
                    self.send_json(app.list_checkpoints())
                elif path == "/api/demo-corpus":
                    corpus = files("llms_from_scratch.examples").joinpath("kazi_k3_corpus.txt").read_text(encoding="utf-8")
                    self.send_json({"corpus": corpus})
                elif path.startswith("/api/jobs/"):
                    job = app.jobs.get(path.rsplit("/", 1)[-1])
                    if job is None:
                        self.send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
                    else:
                        self.send_json(job)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (OSError, RuntimeError, ValueError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            path = unquote(urlparse(self.path).path)
            try:
                if path == "/api/corpus-upload":
                    length = int(self.headers.get("Content-Length", "0"))
                    filename = unquote(self.headers.get("X-Filename", "corpus.txt"))
                    self.send_json(
                        app.store_corpus_upload(self.rfile, length, filename),
                        HTTPStatus.CREATED,
                    )
                    return
                data = self.read_json()
                if path == "/api/train":
                    job_id = app.start_train(data)
                elif path == "/api/generate":
                    job_id = app.start_generate(data)
                elif path == "/api/benchmark":
                    job_id = app.start_benchmark(data)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
            except (json.JSONDecodeError, OSError, RuntimeError, ValueError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    server = ThreadingHTTPServer((host, port), Handler)
    server.app = app  # type: ignore[attr-defined]
    return server


def serve_gui(
    host: str = "127.0.0.1",
    port: int = 7860,
    *,
    open_browser: bool = True,
    artifact_dir: Path | None = None,
    default_device: str = "auto",
) -> None:
    server = create_server(
        host,
        port,
        artifact_dir=artifact_dir,
        default_device=default_device,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"Kazi K3 dashboard: {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.app.shutdown()  # type: ignore[attr-defined]
        server.server_close()
