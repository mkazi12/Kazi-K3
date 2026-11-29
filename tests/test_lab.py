import json

import pytest
import torch

from llms_from_scratch.lab import (
    ByteTokenizer,
    CharacterTokenizer,
    ModelConfig,
    TrainConfig,
    benchmark_model,
    generate_text,
    generate_tokens,
    load_checkpoint,
    main,
    save_checkpoint,
    train_model,
    train_model_from_file,
)
from llms_from_scratch.kv_cache.gpt2 import GPTModel


TEST_MODEL_CONFIG = ModelConfig(
    context_length=8,
    embedding_dim=16,
    num_heads=4,
    num_layers=1,
    dropout=0.0,
)


def make_model(vocab_size=8):
    torch.manual_seed(7)
    return GPTModel(TEST_MODEL_CONFIG.to_gpt_config(vocab_size)).eval()


def test_character_tokenizer_round_trip_and_unknown_character():
    tokenizer = CharacterTokenizer.from_text("cab cab")

    assert tokenizer.decode(tokenizer.encode("abc")) == "abc"
    assert tokenizer.vocabulary == (" ", "a", "b", "c")
    with pytest.raises(ValueError, match="absent"):
        tokenizer.encode("z")


def test_byte_tokenizer_and_file_backed_training(tmp_path):
    corpus_path = tmp_path / "large-path.txt"
    corpus_path.write_bytes(("file-backed training data\n" * 40).encode("utf-8"))
    tokenizer = ByteTokenizer.from_file(corpus_path)

    assert tokenizer.decode(tokenizer.encode("training")) == "training"

    model, trained_tokenizer, history = train_model_from_file(
        corpus_path,
        TEST_MODEL_CONFIG,
        TrainConfig(steps=1, batch_size=2, eval_interval=1, eval_batches=1),
        torch.device("cpu"),
    )
    checkpoint = tmp_path / "file-backed.pt"
    save_checkpoint(
        checkpoint,
        model,
        trained_tokenizer,
        TEST_MODEL_CONFIG,
        TrainConfig(steps=1, batch_size=2, eval_interval=1, eval_batches=1),
        history,
    )
    _, restored_tokenizer, payload = load_checkpoint(checkpoint, torch.device("cpu"))

    assert isinstance(restored_tokenizer, ByteTokenizer)
    assert payload["tokenizer_type"] == "byte"
    assert history[0]["step"] == 1


def test_model_config_rejects_incompatible_heads():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(embedding_dim=10, num_heads=3).validate()


def test_auto_device_prefers_cuda_and_falls_back_to_cpu(monkeypatch):
    from llms_from_scratch.lab import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"


def test_cached_and_uncached_generation_match():
    model = make_model()
    prompt = torch.tensor([[1, 2, 3]])

    cached = generate_tokens(model, prompt, 4, use_cache=True)
    uncached = generate_tokens(model, prompt, 4, use_cache=False)

    assert torch.equal(cached, uncached)


def test_checkpoint_round_trip(tmp_path):
    model = make_model(vocab_size=4)
    tokenizer = CharacterTokenizer("abcd")
    train_config = TrainConfig(steps=1, batch_size=1, eval_interval=1, eval_batches=1)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model, tokenizer, TEST_MODEL_CONFIG, train_config, [])

    loaded, loaded_tokenizer, payload = load_checkpoint(checkpoint, torch.device("cpu"))

    assert loaded_tokenizer.vocabulary == tokenizer.vocabulary
    assert payload["format_version"] == 1
    assert all(
        torch.equal(model.state_dict()[name], loaded.state_dict()[name])
        for name in model.state_dict()
    )


def test_training_smoke_test_and_text_generation():
    corpus = ("to be or not to be, that is the question.\n" * 8)
    train_config = TrainConfig(
        steps=2,
        batch_size=2,
        eval_interval=1,
        eval_batches=1,
        seed=3,
    )
    model, tokenizer, history = train_model(
        corpus,
        TEST_MODEL_CONFIG,
        train_config,
        torch.device("cpu"),
    )

    generated = generate_text(model, tokenizer, "to ", 3, torch.device("cpu"), temperature=0)

    assert generated.startswith("to ")
    assert len(generated) == 6
    assert [record["step"] for record in history] == [1, 2]


def test_generated_text_preserves_prompt_trimmed_from_model_context():
    tokenizer = CharacterTokenizer("abcd")

    generated = generate_text(
        make_model(vocab_size=4),
        tokenizer,
        "abcd",
        8,
        torch.device("cpu"),
        temperature=0,
    )

    assert generated.startswith("abcd")
    assert len(generated) == 12


def test_benchmark_returns_machine_readable_metrics():
    result = benchmark_model(
        make_model(),
        torch.device("cpu"),
        prompt_length=3,
        max_new_tokens=2,
        repeats=1,
        warmups=0,
    )

    assert result["outputs_match"] is True
    assert result["cached"]["tokens_per_second"] > 0
    assert result["cached"]["median_prefill_ms"] > 0
    assert result["cached"]["median_decode_ms"] > 0
    assert result["cached"]["decode_tokens_per_second"] > 0
    assert result["uncached"]["median_latency_ms"] > 0


def test_cli_inspect_outputs_json(tmp_path, capsys):
    model = make_model(vocab_size=4)
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(
        checkpoint,
        model,
        CharacterTokenizer("abcd"),
        TEST_MODEL_CONFIG,
        TrainConfig(steps=1, batch_size=1, eval_interval=1, eval_batches=1),
        [{"step": 1, "train_loss": 1.0, "validation_loss": 1.1}],
    )

    assert main(["inspect", str(checkpoint)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["vocabulary_size"] == 4
    assert output["latest_metrics"][0]["step"] == 1


def test_cli_exposes_gui_command():
    from llms_from_scratch.lab import build_parser

    args = build_parser().parse_args(["gui", "--port", "9000", "--no-browser"])

    assert args.command == "gui"
    assert args.port == 9000
    assert args.no_browser is True
