"""Minimal contributor fixture tests for adding a custom EvalDataset or non-GLM Backbone."""

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import save_file
import torch

from evalkit.datasets.base import EvalDataset
from modeling_projector import build
from scipkit import ProjectorSession


@dataclass(frozen=True)
class _ToyItem:
    eval_id: str
    target: float


class _ToyDataset(EvalDataset[_ToyItem]):
    name = "toy-mae"
    protocol = "toy-mae-v1"

    def load(self, references: Path) -> list[_ToyItem]:
        rows = [json.loads(line) for line in references.read_text().splitlines() if line.strip()]
        return [_ToyItem(row["eval_id"], float(row["target"])) for row in rows]

    def metadata(self, references: Sequence[_ToyItem]) -> dict[str, Any]:
        return {"count": len(references)}

    def score_items(
        self, references: Sequence[_ToyItem], predictions: Mapping[str, Mapping[str, Any]], *, workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        errors = []
        rows = []
        for item in references:
            pred = predictions.get(item.eval_id)
            try:
                value = float(pred["content"]) if pred else float("nan")
            except (KeyError, TypeError, ValueError):
                value = float("nan")
            valid = value == value
            if valid:
                errors.append(abs(value - item.target))
            rows.append({"eval_id": item.eval_id, "valid": valid, "target": item.target, "pred": value})
        mae = sum(errors) / len(errors) if errors else float("nan")
        return {"metric": "MAE", "score": mae, "n": len(references), "valid": len(errors)}, rows


def test_minimal_eval_dataset_fixture(tmp_path: Path) -> None:
    refs = tmp_path / "refs.jsonl"
    refs.write_text('{"eval_id": "toy:0", "target": 1.5}\n{"eval_id": "toy:1", "target": 2.0}\n')
    result = _ToyDataset().score(
        refs,
        {
            "toy:0": {"eval_id": "toy:0", "content": "1.0", "status": "ok"},
            "toy:1": {"eval_id": "toy:1", "content": "2.0", "status": "ok"},
        },
    )
    assert result.metrics["score"] == pytest.approx(0.25)
    assert result.metrics["valid"] == 2


@pytest.mark.parametrize("qwen", [False, True], ids=["minimal", "qwen3.8-27b"])
def test_minimal_custom_backbone_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qwen: bool,
) -> None:
    class _MinimalTokenizer:
        pad_token_id = 0
        _vocab: dict[str, int] = {}

        @classmethod
        def from_pretrained(cls, path: Path, *, local_files_only: bool) -> "_MinimalTokenizer":
            return cls()

        def apply_chat_template(
            self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool,
            **kwargs: Any,
        ) -> str:
            assert not tokenize and add_generation_prompt
            assert kwargs == ({"enable_thinking": False} if qwen else {})
            return " ".join(m["content"] for m in messages) + " <asst>"

        def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
            return {"input_ids": [self._vocab.setdefault(w, len(self._vocab) + 1) for w in text.split()]}

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", _MinimalTokenizer.from_pretrained)

    base = tmp_path / "backbone"
    base.mkdir()
    if qwen:
        config = {"text_config": {"eos_token_id": 248044}}
        key = "model.language_model.embed_tokens.weight"
        shard = "model-00003-of-00018.safetensors"
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: shard}}))
    else:
        config = {"eos_token_id": [99]}
        key, shard = "model.embed_tokens.weight", "model.safetensors"
    (base / "config.json").write_text(json.dumps(config))
    save_file({key: torch.zeros((64, 8))}, str(base / shard))

    torch.manual_seed(0)
    ckpt = tmp_path / "proj"
    ckpt.mkdir()
    spec = {
        "kind": "atom", "modality": "cif", "feature_dim": 4, "tokens": None,
        "hidden_dim": 16, "index_dim": 4, "max_atoms": 8,
    }
    save_file(build(spec, 8).state_dict(), str(ckpt / "projector.safetensors"))
    prompt_cfg: dict[str, Any] = {"system": "Read payload.", "names": [["crystal"]], "atom_numbering": False}
    if qwen:
        prompt_cfg["template_kwargs"] = {"enable_thinking": False}
    (ckpt / "config.json").write_text(json.dumps({
        "task": "cif/jarvis",
        "projector": spec,
        "output_dim": 8,
        "weights": "projector.safetensors",
        "base_model": {"repo_id": "custom/backbone"},
        "prompt": prompt_cfg,
    }))

    session = ProjectorSession(
        base, ckpt, Path("modeling_projector.py").resolve(),
        embed_key=key if qwen else None, template_kwargs={"enable_thinking": False} if qwen else {},
    )
    question = "Predict energy."
    ids, spans, _, _ = session.prompt_spec(question, 3)
    body = session.body(torch.ones((3, 4)), question=question)
    assert body["stop_token_ids"] == ([248044] if qwen else [99])
    embeds = torch.load(io.BytesIO(base64.b64decode(body["prompt_embeds"])), weights_only=True)
    assert embeds.shape == (len(ids), 8)
    [(start, count)] = spans
    assert count == 3
    # Text rows are zeros, so only the preserved marker should contain projected features.
    assert embeds[:start].count_nonzero() == embeds[start + count:].count_nonzero() == 0
    assert embeds[start:start + count].count_nonzero() > 0
    if qwen:
        # Auto-detection (used by examples/vllm_projector.py) should resolve the same shard key and template_kwargs.
        auto_session = ProjectorSession(base, ckpt, Path("modeling_projector.py").resolve())
        auto_body = auto_session.body(torch.ones((3, 4)), question=question)
        assert auto_body["stop_token_ids"] == [248044]
        auto_embeds = torch.load(io.BytesIO(base64.b64decode(auto_body["prompt_embeds"])), weights_only=True)
        assert torch.equal(auto_embeds, embeds)
