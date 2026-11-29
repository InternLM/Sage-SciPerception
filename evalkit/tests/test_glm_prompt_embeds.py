import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest

from evalkit.glm_prompt_embeds import (
    MARKER,
    GlmProjectorPrompt,
    build_prompt_messages,
    payload_pieces,
    tokenize_payload_prefix,
)

SPEC = {
    "system": "Read the scientific payload.",
    "names": [["Spectra"], ["First spectra", "Second spectra"]],
    "template_kwargs": {"reasoning_effort": "low"},
}


class StubTokenizer:
    pad_token_id: int | None = 0

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [100 + index for index, _ in enumerate(text.split())]}


def test_payload_pieces_respects_numbering_and_labels() -> None:
    assert payload_pieces(4, False) == [("", 4)]
    assert payload_pieces(3, True) == [("[0]", 1), (" [1]", 1), (" [2]", 1)]
    assert payload_pieces(3, True, numbering_start=5) == [("[5]", 1), (" [6]", 1), (" [7]", 1)]
    assert payload_pieces(3, True, labels=["IR", None, "UV"]) == [("[IR]", 1), ("", 1), (" [UV]", 1)]
    with pytest.raises(ValueError, match="payload labels length"):
        payload_pieces(2, True, labels=[0])


def test_tokenize_payload_prefix_supports_numbering_labels_and_multi_objects() -> None:
    messages = build_prompt_messages(SPEC, "Compare peaks.", 2)
    assert messages[1]["content"] == f"First spectra:\n{MARKER}\nSecond spectra:\n{MARKER}\n\nQuestion: Compare peaks."
    rendered = f"<sys> {messages[0]['content']} <user> {messages[1]['content']} <assistant>"

    ids, spans, text = tokenize_payload_prefix(
        StubTokenizer(),
        rendered,
        [2, 3],
        numbering=True,
        labels=[[10, 11], [0, None, 2]],
    )
    assert spans == [
        (spans[0][0], 1),
        (spans[0][0] + 2, 1),
        (spans[2][0], 1),
        (spans[2][0] + 1, 1),
        (spans[2][0] + 3, 1),
    ]
    for start, count in spans:
        assert ids[start : start + count] == [0] * count
    assert "[10]<1 payload vectors> [11]<1 payload vectors>" in text
    assert "[0]<1 payload vectors><1 payload vectors> [2]<1 payload vectors>" in text


def test_tokenize_payload_prefix_rejects_mismatched_markers_and_labels() -> None:
    with pytest.raises(ValueError, match="payload marker"):
        tokenize_payload_prefix(StubTokenizer(), "no marker here", [2])
    with pytest.raises(ValueError, match="payload labels"):
        tokenize_payload_prefix(StubTokenizer(), f"a {MARKER} b", [2], numbering=True, labels=[[0]])


def test_glm_projector_prompt_body_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import sys
    import types

    class FakeAutoTokenizer:
        pad_token_id = 0

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "FakeAutoTokenizer":
            return cls()

        def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
            return {"input_ids": [1 + (sum(map(ord, tok)) % 7) for tok in text.split()]}

        def apply_chat_template(self, messages: Any, tokenize: bool = False,
                                add_generation_prompt: bool = True, **kwargs: Any) -> str:
            return " ".join(m["content"] for m in messages) + " <assistant>"

        def decode(self, ids: list[int]) -> str:
            return " ".join(map(str, ids))

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=FakeAutoTokenizer))

    base_model = tmp_path / "base"
    base_model.mkdir()
    (base_model / "config.json").write_text(json.dumps({"eos_token_id": [2]}))

    projector_dir = tmp_path / "projector"
    projector_dir.mkdir()
    (projector_dir / "config.json").write_text(
        json.dumps({
            "weights": "weights.bin",
            "output_dim": 4,
            "base_model": "stub",
            "projector": {"kind": "atom", "feature_dim": 3, "discrete_sizes": [3], "side_dim": 2},
            "prompt": {**SPEC, "atom_numbering": True},
        })
    )
    (projector_dir / "weights.bin").write_bytes(b"stub")

    code_path = tmp_path / "modeling_projector.py"
    code_path.write_text("# stub\n")

    class FakeModel:
        needs_side = True
        needs_counts = True

        def __init__(self) -> None:
            self.discrete = [object()]
            self.called_with: dict[str, Any] = {}

        def __call__(self, values: Any, atom_indices: Any, discrete: Any = None, *,
                     side: Any = None, counts: Any = None) -> Any:
            self.called_with = {"atom_indices": atom_indices, "discrete": discrete, "side": side, "counts": counts}
            return torch.full((values.shape[0], 4), 9.0)

    fake_model = FakeModel()
    prompt = GlmProjectorPrompt(
        base_model, projector_dir, code_path, "Predict.", [2, 3],
        payload_labels=[["A", "B"], ["C", None, "D"]],
    )
    prompt._model = fake_model
    prompt._text = torch.zeros((len(prompt.ids), 4), dtype=torch.float32)

    body = prompt.body(
        torch.ones((5, 3)),
        discrete=torch.zeros((5, 1), dtype=torch.long),
        side=torch.ones((5, 2)),
        temperature=0.0,
    )
    assert fake_model.called_with["counts"].tolist() == [2, 3]
    assert fake_model.called_with["atom_indices"].tolist() == [0, 1, 0, 1, 2]
    loaded = torch.load(io.BytesIO(base64.b64decode(body["prompt_embeds"])))
    assert loaded.shape == (len(prompt.ids), 4)
    for start, count in prompt.spans:
        assert torch.all(loaded[start : start + count] == 9.0)
    assert body["stop_token_ids"] == [2]
