

from __future__ import annotations

import argparse
import json
import math
import mmap
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from .generate import trim_input_tensor
from .kv_cache.gpt2 import GPTModel
from .kv_cache.utils import KVCache


CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class ModelConfig:
    """Validated architecture settings for a compact GPT model."""

    context_length: int = 64
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    qkv_bias: bool = False

    def validate(self) -> None:
        if self.context_length < 2:
            raise ValueError("context_length must be at least 2")
        if min(self.embedding_dim, self.num_heads, self.num_layers) < 1:
            raise ValueError("embedding_dim, num_heads, and num_layers must be positive")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

    def to_gpt_config(self, vocab_size: int) -> dict[str, int | float | bool]:
        self.validate()
        if vocab_size < 2:
            raise ValueError("the corpus must contain at least two unique characters")
        return {
            "vocab_size": vocab_size,
            "context_length": self.context_length,
            "emb_dim": self.embedding_dim,
            "n_heads": self.num_heads,
            "n_layers": self.num_layers,
            "drop_rate": self.dropout,
            "qkv_bias": self.qkv_bias,
        }


@dataclass(frozen=True)
class TrainConfig:
    """Optimization settings kept in every checkpoint for reproducibility."""

    steps: int = 300
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    validation_fraction: float = 0.1
    eval_interval: int = 50
    eval_batches: int = 10
    seed: int = 42

    def validate(self) -> None:
        if min(self.steps, self.batch_size, self.eval_interval, self.eval_batches) < 1:
            raise ValueError("steps, batch_size, eval_interval, and eval_batches must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if not 0.0 < self.validation_fraction < 0.5:
            raise ValueError("validation_fraction must be between 0 and 0.5")


class CharacterTokenizer:
    """A deterministic, serializable tokenizer for small offline experiments."""

    def __init__(self, vocabulary: Sequence[str]):
        self.vocabulary = tuple(vocabulary)
        if len(self.vocabulary) < 2:
            raise ValueError("vocabulary must contain at least two characters")
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("vocabulary contains duplicate characters")
        self._char_to_id = {character: index for index, character in enumerate(self.vocabulary)}

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text).difference(self._char_to_id))
        if unknown:
            rendered = ", ".join(repr(character) for character in unknown[:5])
            raise ValueError(f"prompt contains characters absent from the training corpus: {rendered}")
        return [self._char_to_id[character] for character in text]

    def decode(self, token_ids: Sequence[int]) -> str:
        try:
            return "".join(self.vocabulary[int(token_id)] for token_id in token_ids)
        except IndexError as error:
            raise ValueError("token ID is outside the tokenizer vocabulary") from error

    def __len__(self) -> int:
        return len(self.vocabulary)


class ByteTokenizer:
    """A compact tokenizer that can be built from a file without loading it."""

    def __init__(self, vocabulary: Sequence[int]):
        self.vocabulary = tuple(int(value) for value in vocabulary)
        if len(self.vocabulary) < 2:
            raise ValueError("vocabulary must contain at least two byte values")
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("vocabulary contains duplicate byte values")
        if any(value < 0 or value > 255 for value in self.vocabulary):
            raise ValueError("byte vocabulary values must be in the range 0..255")
        self._byte_to_id = {value: index for index, value in enumerate(self.vocabulary)}

    @classmethod
    def from_file(cls, path: Path, chunk_size: int = 1024 * 1024) -> "ByteTokenizer":
        seen: set[int] = set()
        with path.open("rb") as source:
            while chunk := source.read(chunk_size):
                seen.update(chunk)
        return cls(sorted(seen))

    def encode(self, text: str) -> list[int]:
        encoded = text.encode("utf-8")
        unknown = sorted(set(encoded).difference(self._byte_to_id))
        if unknown:
            rendered = ", ".join(f"0x{value:02x}" for value in unknown[:5])
            raise ValueError(f"prompt contains bytes absent from the training corpus: {rendered}")
        return [self._byte_to_id[value] for value in encoded]

    def decode(self, token_ids: Sequence[int]) -> str:
        try:
            raw = bytes(self.vocabulary[int(token_id)] for token_id in token_ids)
        except (IndexError, ValueError) as error:
            raise ValueError("token ID is outside the tokenizer vocabulary") from error
        return raw.decode("utf-8", errors="replace")

    def __len__(self) -> int:
        return len(self.vocabulary)


Tokenizer = CharacterTokenizer | ByteTokenizer


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve an explicit device or choose the best locally available option."""

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise ValueError("MPS was requested but is not available")
    if device.type == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise ValueError("XPU was requested but is not available")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _split_tokens(tokens: torch.Tensor, validation_fraction: float, context_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    split_index = int(len(tokens) * (1.0 - validation_fraction))
    train_tokens = tokens[:split_index]
    validation_tokens = tokens[split_index:]
    minimum = context_length + 1
    if len(train_tokens) < minimum or len(validation_tokens) < minimum:
        required = math.ceil(minimum / validation_fraction)
        raise ValueError(
            f"corpus is too short for this configuration; provide about {required} characters "
            f"or reduce context_length (currently {context_length})"
        )
    return train_tokens, validation_tokens


def _sample_batch(
    tokens: torch.Tensor,
    batch_size: int,
    context_length: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(
        0,
        len(tokens) - context_length,
        (batch_size,),
        generator=generator,
    )
    inputs = torch.stack([tokens[start:start + context_length] for start in starts.tolist()])
    targets = torch.stack([tokens[start + 1:start + context_length + 1] for start in starts.tolist()])
    return inputs.to(device), targets.to(device)


@torch.no_grad()
def _estimate_loss(
    model: GPTModel,
    tokens: torch.Tensor,
    config: TrainConfig,
    context_length: int,
    generator: torch.Generator,
    device: torch.device,
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(config.eval_batches):
        inputs, targets = _sample_batch(tokens, config.batch_size, context_length, generator, device)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        losses.append(float(loss.item()))
    model.train()
    return statistics.fmean(losses)


def train_model(
    corpus: str,
    model_config: ModelConfig,
    train_config: TrainConfig,
    device: torch.device,
    progress: Callable[[dict[str, float | int]], None] | None = None,
) -> tuple[GPTModel, CharacterTokenizer, list[dict[str, float | int]]]:
    """Train a character-level GPT and return it with its tokenizer and metrics."""

    model_config.validate()
    train_config.validate()
    tokenizer = CharacterTokenizer.from_text(corpus)
    tokens = torch.tensor(tokenizer.encode(corpus), dtype=torch.long)
    train_tokens, validation_tokens = _split_tokens(
        tokens, train_config.validation_fraction, model_config.context_length
    )

    seed_everything(train_config.seed)
    batch_generator = torch.Generator().manual_seed(train_config.seed)
    eval_generator = torch.Generator().manual_seed(train_config.seed + 1)
    model = GPTModel(model_config.to_gpt_config(len(tokenizer))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    history: list[dict[str, float | int]] = []

    model.train()
    for step in range(1, train_config.steps + 1):
        inputs, targets = _sample_batch(
            train_tokens,
            train_config.batch_size,
            model_config.context_length,
            batch_generator,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % train_config.eval_interval == 0 or step == train_config.steps:
            metrics: dict[str, float | int] = {
                "step": step,
                "train_loss": round(float(loss.item()), 6),
                "validation_loss": round(
                    _estimate_loss(
                        model,
                        validation_tokens,
                        train_config,
                        model_config.context_length,
                        eval_generator,
                        device,
                    ),
                    6,
                ),
            }
            history.append(metrics)
            if progress:
                progress(metrics)

    model.eval()
    return model, tokenizer, history


def _sample_mapped_batch(
    corpus: mmap.mmap,
    start: int,
    end: int,
    batch_size: int,
    context_length: int,
    generator: torch.Generator,
    device: torch.device,
    byte_to_id: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(
        start,
        end - context_length,
        (batch_size,),
        generator=generator,
    ).tolist()
    windows = torch.tensor(
        [
            [byte_to_id[value] for value in corpus[offset:offset + context_length + 1]]
            for offset in starts
        ],
        dtype=torch.long,
    )
    return windows[:, :-1].to(device), windows[:, 1:].to(device)


@torch.no_grad()
def _estimate_mapped_loss(
    model: GPTModel,
    corpus: mmap.mmap,
    start: int,
    end: int,
    config: TrainConfig,
    context_length: int,
    generator: torch.Generator,
    device: torch.device,
    byte_to_id: Sequence[int],
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(config.eval_batches):
        inputs, targets = _sample_mapped_batch(
            corpus,
            start,
            end,
            config.batch_size,
            context_length,
            generator,
            device,
            byte_to_id,
        )
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        losses.append(float(loss.item()))
    model.train()
    return statistics.fmean(losses)


def train_model_from_file(
    corpus_path: Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
    device: torch.device,
    progress: Callable[[dict[str, float | int]], None] | None = None,
) -> tuple[GPTModel, ByteTokenizer, list[dict[str, float | int]]]:
    """Train from a memory-mapped UTF-8 file with bounded host-memory usage."""

    model_config.validate()
    train_config.validate()
    corpus_path = corpus_path.resolve()
    if not corpus_path.is_file():
        raise FileNotFoundError(f"corpus not found: {corpus_path}")
    tokenizer = ByteTokenizer.from_file(corpus_path)
    corpus_size = corpus_path.stat().st_size
    split_index = int(corpus_size * (1.0 - train_config.validation_fraction))
    minimum = model_config.context_length + 1
    if split_index < minimum or corpus_size - split_index < minimum:
        required = math.ceil(minimum / train_config.validation_fraction)
        raise ValueError(
            f"corpus is too short for this configuration; provide about {required} bytes "
            f"or reduce context_length (currently {model_config.context_length})"
        )
    byte_to_id = [-1] * 256
    for token_id, value in enumerate(tokenizer.vocabulary):
        byte_to_id[value] = token_id

    seed_everything(train_config.seed)
    batch_generator = torch.Generator().manual_seed(train_config.seed)
    eval_generator = torch.Generator().manual_seed(train_config.seed + 1)
    model = GPTModel(model_config.to_gpt_config(len(tokenizer))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    history: list[dict[str, float | int]] = []

    with corpus_path.open("rb") as source, mmap.mmap(
        source.fileno(), length=0, access=mmap.ACCESS_READ
    ) as corpus:
        model.train()
        for step in range(1, train_config.steps + 1):
            inputs, targets = _sample_mapped_batch(
                corpus,
                0,
                split_index,
                train_config.batch_size,
                model_config.context_length,
                batch_generator,
                device,
                byte_to_id,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            if step == 1 or step % train_config.eval_interval == 0 or step == train_config.steps:
                metrics: dict[str, float | int] = {
                    "step": step,
                    "train_loss": round(float(loss.item()), 6),
                    "validation_loss": round(
                        _estimate_mapped_loss(
                            model,
                            corpus,
                            split_index,
                            corpus_size,
                            train_config,
                            model_config.context_length,
                            eval_generator,
                            device,
                            byte_to_id,
                        ),
                        6,
                    ),
                }
                history.append(metrics)
                if progress:
                    progress(metrics)

    model.eval()
    return model, tokenizer, history


def save_checkpoint(
    path: Path,
    model: GPTModel,
    tokenizer: Tokenizer,
    model_config: ModelConfig,
    train_config: TrainConfig,
    history: list[dict[str, float | int]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_VERSION,
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "vocabulary": list(tokenizer.vocabulary),
        "tokenizer_type": "byte" if isinstance(tokenizer, ByteTokenizer) else "character",
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "history": history,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[GPTModel, Tokenizer, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        payload = torch.load(path, map_location=device)
    if payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("unsupported checkpoint format")
    model_config = ModelConfig(**payload["model_config"])
    tokenizer = (
        ByteTokenizer(payload["vocabulary"])
        if payload.get("tokenizer_type") == "byte"
        else CharacterTokenizer(payload["vocabulary"])
    )
    model = GPTModel(model_config.to_gpt_config(len(tokenizer))).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, tokenizer, payload


def _next_token(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
    logits = logits[:, -1, :]
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        top_k = min(top_k, logits.shape[-1])
        threshold = torch.topk(logits, top_k).values[:, -1, None]
        logits = logits.masked_fill(logits < threshold, -torch.inf)
    if temperature == 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    probabilities = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


@torch.no_grad()
def generate_tokens(
    model: GPTModel,
    prompt: torch.Tensor,
    max_new_tokens: int,
    *,
    use_cache: bool = True,
    temperature: float = 0.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """Generate tokens with either incremental KV caching or full recomputation."""

    if prompt.ndim != 2 or prompt.shape[0] < 1 or prompt.shape[1] < 1:
        raise ValueError("prompt must have shape [batch, sequence] with at least one token")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    context_length = int(model.cfg["context_length"])
    prompt = trim_input_tensor(prompt, context_length, max_new_tokens)
    generated = prompt
    model.eval()

    if max_new_tokens == 0:
        return generated
    if use_cache:
        cache = KVCache(n_layers=int(model.cfg["n_layers"]))
        model.reset_kv_cache()
        logits = model(generated, cache=cache)
        for step in range(max_new_tokens):
            next_token = _next_token(logits, temperature, top_k)
            generated = torch.cat((generated, next_token), dim=1)
            if step + 1 < max_new_tokens:
                logits = model(next_token, cache=cache)
    else:
        for _ in range(max_new_tokens):
            logits = model(generated[:, -context_length:])
            next_token = _next_token(logits, temperature, top_k)
            generated = torch.cat((generated, next_token), dim=1)
    return generated


def generate_text(
    model: GPTModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
    *,
    use_cache: bool = True,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 42,
) -> str:
    seed_everything(seed)
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("prompt cannot be empty")
    token_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = generate_tokens(
        model,
        token_tensor,
        max_new_tokens,
        use_cache=use_cache,
        temperature=temperature,
        top_k=top_k,
    )
    generated_ids = output[0].tolist()
    continuation_ids = generated_ids[-max_new_tokens:] if max_new_tokens else []
    return tokenizer.decode([*prompt_ids, *continuation_ids])


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark_model(
    model: GPTModel,
    device: torch.device,
    *,
    prompt_length: int = 32,
    max_new_tokens: int = 16,
    repeats: int = 5,
    warmups: int = 1,
    seed: int = 42,
) -> dict:
    """Benchmark decoding paths and verify that their greedy outputs match."""

    context_length = int(model.cfg["context_length"])
    if prompt_length < 1 or max_new_tokens < 1 or repeats < 1 or warmups < 0:
        raise ValueError("prompt_length, max_new_tokens, and repeats must be positive")
    if prompt_length + max_new_tokens > context_length:
        raise ValueError("prompt_length + max_new_tokens cannot exceed the model context length")
    seed_everything(seed)
    prompt = torch.randint(
        0,
        int(model.cfg["vocab_size"]),
        (1, prompt_length),
        device=device,
    )

    model.eval()

    def run(use_cache: bool) -> tuple[torch.Tensor, dict[str, float]]:
        generated = prompt.clone()
        cache = KVCache(n_layers=int(model.cfg["n_layers"])) if use_cache else None
        if use_cache:
            model.reset_kv_cache()

        _synchronize(device)
        prefill_started = time.perf_counter()
        logits = model(generated, cache=cache)
        _synchronize(device)
        prefill_elapsed = time.perf_counter() - prefill_started

        decode_started = time.perf_counter()
        for step in range(max_new_tokens):
            next_token = _next_token(logits, temperature=0.0, top_k=None)
            generated = torch.cat((generated, next_token), dim=1)
            if step + 1 < max_new_tokens:
                model_input = next_token if use_cache else generated[:, -context_length:]
                logits = model(model_input, cache=cache)
        _synchronize(device)
        decode_elapsed = time.perf_counter() - decode_started
        return generated, {
            "prefill": prefill_elapsed,
            "decode": decode_elapsed,
            "total": prefill_elapsed + decode_elapsed,
        }

    for _ in range(warmups):
        run(False)
        run(True)

    timings = {
        "uncached": {"prefill": [], "decode": [], "total": []},
        "cached": {"prefill": [], "decode": [], "total": []},
    }
    outputs: dict[str, torch.Tensor] = {}
    for _ in range(repeats):
        for label, enabled in (("uncached", False), ("cached", True)):
            outputs[label], measured = run(enabled)
            for phase, elapsed in measured.items():
                timings[label][phase].append(elapsed)

    if not torch.equal(outputs["uncached"], outputs["cached"]):
        raise RuntimeError("cached and uncached greedy decoding produced different tokens")

    def summarize(values: dict[str, list[float]]) -> dict[str, float]:
        median_total = statistics.median(values["total"])
        median_decode = statistics.median(values["decode"])
        return {
            "mean_latency_ms": round(statistics.fmean(values["total"]) * 1000, 3),
            "median_latency_ms": round(median_total * 1000, 3),
            "median_prefill_ms": round(statistics.median(values["prefill"]) * 1000, 3),
            "median_decode_ms": round(median_decode * 1000, 3),
            "tokens_per_second": round(max_new_tokens / median_total, 2),
            "decode_tokens_per_second": round(max_new_tokens / median_decode, 2),
        }

    uncached = summarize(timings["uncached"])
    cached = summarize(timings["cached"])
    return {
        "device": str(device),
        "torch_version": torch.__version__,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
        },
        "parameter_count": count_parameters(model),
        "prompt_tokens": prompt_length,
        "generated_tokens": max_new_tokens,
        "repeats": repeats,
        "outputs_match": True,
        "uncached": uncached,
        "cached": cached,
        "speedup": round(uncached["median_latency_ms"] / cached["median_latency_ms"], 3),
    }


def model_summary(model: GPTModel, tokenizer: Tokenizer, payload: dict | None = None) -> dict:
    summary = {
        "parameter_count": count_parameters(model),
        "vocabulary_size": len(tokenizer),
        "model_config": {
            "context_length": model.cfg["context_length"],
            "embedding_dim": model.cfg["emb_dim"],
            "num_heads": model.cfg["n_heads"],
            "num_layers": model.cfg["n_layers"],
            "dropout": model.cfg["drop_rate"],
            "qkv_bias": model.cfg["qkv_bias"],
        },
    }
    if payload:
        summary["training"] = payload.get("train_config", {})
        summary["latest_metrics"] = payload.get("history", [])[-1:]
    return summary


def _markdown_report(result: dict) -> str:
    return (
        "# KV-cache benchmark\n\n"
        f"- Device: `{result['device']}`\n"
        f"- Platform: `{result['platform']['system']} {result['platform']['release']} "
        f"({result['platform']['machine']})`\n"
        f"- PyTorch: `{result['torch_version']}`\n"
        f"- Parameters: `{result['parameter_count']:,}`\n"
        f"- Workload: `{result['prompt_tokens']}` prompt + `{result['generated_tokens']}` generated tokens\n"
        f"- Greedy outputs match: `{result['outputs_match']}`\n\n"
        "| Decoder | Median latency | Throughput |\n"
        "|---|---:|---:|\n"
        f"| Uncached | {result['uncached']['median_latency_ms']:.3f} ms | "
        f"{result['uncached']['tokens_per_second']:.2f} tok/s |\n"
        f"| KV cached | {result['cached']['median_latency_ms']:.3f} ms | "
        f"{result['cached']['tokens_per_second']:.2f} tok/s |\n\n"
        f"**Observed speedup: {result['speedup']:.3f}x**\n"
    )


def _write_report(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".md":
        path.write_text(_markdown_report(result), encoding="utf-8")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kazi-k3-cli",
        description="Train and benchmark a GPT-style language model from scratch.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train a character-level GPT on a text file")
    train.add_argument("corpus", type=Path)
    train.add_argument("--output", type=Path, default=Path("artifacts/tiny-gpt.pt"))
    train.add_argument("--steps", type=int, default=300)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--eval-interval", type=int, default=50)
    train.add_argument("--eval-batches", type=int, default=10)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="auto")
    _add_model_arguments(train)

    generate = subparsers.add_parser("generate", help="generate text from a saved checkpoint")
    generate.add_argument("checkpoint", type=Path)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--max-new-tokens", type=int, default=40)
    generate.add_argument("--temperature", type=float, default=0.8)
    generate.add_argument("--top-k", type=int)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--no-cache", action="store_true")
    generate.add_argument("--device", default="auto")

    benchmark = subparsers.add_parser("benchmark", help="compare cached and uncached decoding")
    benchmark.add_argument("checkpoint", type=Path)
    benchmark.add_argument("--prompt-length", type=int, default=32)
    benchmark.add_argument("--max-new-tokens", type=int, default=16)
    benchmark.add_argument("--repeats", type=int, default=5)
    benchmark.add_argument("--warmups", type=int, default=1)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--output", type=Path)
    benchmark.add_argument("--device", default="auto")

    inspect = subparsers.add_parser("inspect", help="show checkpoint architecture and training metadata")
    inspect.add_argument("checkpoint", type=Path)
    inspect.add_argument("--device", default="cpu")

    gui = subparsers.add_parser("gui", help="launch the local training and inference dashboard")
    gui.add_argument("--host", default="127.0.0.1")
    gui.add_argument("--port", type=int, default=7860)
    gui.add_argument("--device", default="auto")
    gui.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    gui.add_argument("--no-browser", action="store_true")

    desktop = subparsers.add_parser("desktop", help="launch the native desktop application")
    desktop.add_argument("--width", type=int, default=1280)
    desktop.add_argument("--height", type=int, default=820)
    desktop.add_argument("--maximized", action="store_true")
    desktop.add_argument("--device", default="auto")
    desktop.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    desktop.add_argument("--debug", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        device = resolve_device(args.device)
        if args.command == "train":
            corpus = args.corpus.read_text(encoding="utf-8")
            model_config = ModelConfig(
                context_length=args.context_length,
                embedding_dim=args.embedding_dim,
                num_heads=args.num_heads,
                num_layers=args.num_layers,
                dropout=args.dropout,
            )
            train_config = TrainConfig(
                steps=args.steps,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                eval_interval=args.eval_interval,
                eval_batches=args.eval_batches,
                seed=args.seed,
            )

            def show_progress(metrics: dict[str, float | int]) -> None:
                print(
                    f"step={metrics['step']} train_loss={metrics['train_loss']:.4f} "
                    f"validation_loss={metrics['validation_loss']:.4f}",
                    file=sys.stderr,
                )

            model, tokenizer, history = train_model(
                corpus, model_config, train_config, device, show_progress
            )
            save_checkpoint(args.output, model, tokenizer, model_config, train_config, history)
            result = model_summary(model, tokenizer)
            result.update({"checkpoint": str(args.output), "device": str(device), "history": history})
            print(json.dumps(result, indent=2))
        elif args.command == "generate":
            model, tokenizer, _ = load_checkpoint(args.checkpoint, device)
            print(
                generate_text(
                    model,
                    tokenizer,
                    args.prompt,
                    args.max_new_tokens,
                    device,
                    use_cache=not args.no_cache,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=args.seed,
                )
            )
        elif args.command == "benchmark":
            model, _, _ = load_checkpoint(args.checkpoint, device)
            result = benchmark_model(
                model,
                device,
                prompt_length=args.prompt_length,
                max_new_tokens=args.max_new_tokens,
                repeats=args.repeats,
                warmups=args.warmups,
                seed=args.seed,
            )
            if args.output:
                _write_report(args.output, result)
            print(json.dumps(result, indent=2))
        elif args.command == "inspect":
            model, tokenizer, payload = load_checkpoint(args.checkpoint, device)
            print(json.dumps(model_summary(model, tokenizer, payload), indent=2))
        elif args.command == "gui":
            from .gui import serve_gui

            serve_gui(
                args.host,
                args.port,
                open_browser=not args.no_browser,
                artifact_dir=args.artifacts,
                default_device=args.device,
            )
        else:
            from .desktop import launch_desktop

            launch_desktop(
                width=args.width,
                height=args.height,
                maximized=args.maximized,
                debug=args.debug,
                artifact_dir=args.artifacts,
                default_device=args.device,
            )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
