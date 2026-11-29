"""GLM chat prompt with a scientific projector payload, encoded as vLLM `prompt_embeds`.

The prefix follows the historical training and evaluation layout: checkpoint system text, one or more
`<payload name>:\\n<payload vectors>` turns, `Question: <question>`, the chat template with the
checkpoint's template arguments, and the generation prompt. Supports single/multi-object payloads,
`atom_numbering`, `numbering_start`, `payload_labels`, and optional `discrete`/`side`/`counts`.
Needs torch, transformers and safetensors at run time; scoring never imports this module.
"""

import base64
from collections.abc import Mapping, Sequence
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import threading
from typing import Any

MARKER = "￰SAGE_PAYLOAD￱"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def payload_pieces(
    count: int,
    numbering: bool,
    labels: Sequence[Any] | None = None,
    numbering_start: int = 0,
) -> list[tuple[str, int]]:
    """Return `(text_label, span_length)` pieces for one scientific object."""
    if count <= 0:
        raise ValueError(f"every scientific object needs at least one payload row, got {count}")
    if not numbering:
        return [("", count)]
    resolved: Sequence[Any] = range(numbering_start, numbering_start + count) if labels is None else labels
    if len(resolved) != count:
        raise ValueError(f"payload labels length {len(resolved)} differs from payload count {count}")
    return [
        ("" if label is None else f"[{label}]" if index == 0 else f" [{label}]", 1)
        for index, label in enumerate(resolved)
    ]


def build_prompt_messages(
    spec: Mapping[str, Any],
    question: str,
    objects: int,
    *,
    system: str | None = None,
) -> list[dict[str, str]]:
    """Build system + user messages with one payload marker per scientific object."""
    if objects < 1 or objects > len(spec["names"]):
        raise ValueError(f"prompt names do not support {objects} objects")
    names = spec["names"][objects - 1]
    if len(names) != objects:
        raise ValueError(f"prompt names {names} do not cover {objects} objects")
    body = "\n".join(f"{name}:\n{MARKER}" for name in names)
    sys_text = spec["system"] if system is None else system
    return [{"role": "system", "content": sys_text}, {"role": "user", "content": f"{body}\n\nQuestion: {question}"}]


def tokenize_payload_prefix(
    tokenizer: Any,
    text: str,
    lengths: Sequence[int],
    *,
    numbering: bool = False,
    labels: Sequence[Sequence[Any]] | None = None,
    numbering_start: int = 0,
) -> tuple[list[int], list[tuple[int, int]], str]:
    """Tokenize rendered template text and replace each payload marker with placeholder spans."""
    pieces = text.split(MARKER)
    if len(pieces) - 1 != len(lengths):
        raise ValueError("chat template did not preserve one payload marker per object")
    if labels is not None and (
        len(labels) != len(lengths)
        or any(len(values) != count for values, count in zip(labels, lengths, strict=True))
    ):
        raise ValueError("payload labels do not match feature positions")

    placeholder = tokenizer.pad_token_id or 0
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    prompt_parts: list[str] = []
    for position, piece in enumerate(pieces):
        prompt_parts.append(piece)
        ids.extend(tokenizer(piece, add_special_tokens=False)["input_ids"])
        if position < len(lengths):
            pos_labels = labels[position] if labels is not None else None
            for label, count in payload_pieces(lengths[position], numbering, pos_labels, numbering_start):
                if label:
                    ids.extend(tokenizer(label, add_special_tokens=False)["input_ids"])
                    prompt_parts.append(label)
                spans.append((len(ids), count))
                ids.extend([placeholder] * count)
                prompt_parts.append(f"<{count} payload vectors>")
    return ids, spans, "".join(prompt_parts)


class GlmProjectorPrompt:
    def __init__(
        self,
        base_model: Path,
        projector: Path,
        projector_code: Path,
        question: str,
        payload_tokens: int | Sequence[int],
        *,
        embedding_rows: Path | None = None,
        payload_labels: Sequence[Sequence[Any]] | None = None,
        system: str | None = None,
    ) -> None:
        from transformers import AutoTokenizer

        lengths = [payload_tokens] if isinstance(payload_tokens, int) else list(payload_tokens)
        if not lengths or any(length <= 0 for length in lengths):
            raise ValueError(f"payload_tokens must be positive, got {payload_tokens!r}")
        self.config = json.loads((projector / "config.json").read_text())
        self.projector_dir, self.projector_code = projector, projector_code
        self.base_model, self.embedding_rows = base_model, embedding_rows
        spec = self.config["prompt"]
        messages = build_prompt_messages(spec, question, len(lengths), system=system)
        tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **spec["template_kwargs"]
        )
        numbering = bool(spec.get("atom_numbering", False))
        numbering_start = int(spec.get("numbering_start", 0))
        ids, spans, prompt_text = tokenize_payload_prefix(
            tokenizer, text, lengths, numbering=numbering, labels=payload_labels, numbering_start=numbering_start
        )
        self.lengths = lengths
        self.spans = spans
        self.start = spans[0][0]
        self.payload_tokens = sum(lengths)
        self.ids = ids
        if len(lengths) == 1 and not numbering:
            before, after = text.split(MARKER)
            prefix = tokenizer(before, add_special_tokens=False)["input_ids"]
            suffix = tokenizer(after, add_special_tokens=False)["input_ids"]
            self.template = tokenizer.decode(prefix) + "<payload>" + tokenizer.decode(suffix)
        else:
            self.template = prompt_text
        language = json.loads((base_model / "config.json").read_text())
        eos = language.get("text_config", language)["eos_token_id"]
        self.stop_token_ids = eos if isinstance(eos, list) else [eos]
        self._model: Any = None
        self._text: Any = None
        self._lock = threading.Lock()

    def identity(self) -> dict[str, Any]:
        """Model part of a run identity: prompt token IDs, text embedding rows, projector weights and code."""
        import torch

        _, text = self.load()
        rows = text.contiguous().view(-1).view(torch.int16).numpy().tobytes()
        return {
            "adapter": "glm-projector-prompt-embeds",
            "base_model": self.config["base_model"],
            "prompt_ids_sha256": hashlib.sha256(json.dumps(self.ids).encode()).hexdigest(),
            "text_embeddings_sha256": hashlib.sha256(rows).hexdigest(),
            "projector_sha256": file_sha256(self.projector_dir / self.config["weights"]),
            "projector_code_sha256": file_sha256(self.projector_code),
        }

    def body(
        self,
        features: Any,
        *,
        discrete: Any = None,
        side: Any = None,
        counts: Any = None,
        atom_indices: Any = None,
        **decoding: Any,
    ) -> dict[str, Any]:
        """Completions request body for one or more objects' encoder states [payload_tokens, feature_dim]."""
        import torch

        model, text = self.load()
        indices = (
            torch.cat([torch.arange(count, dtype=torch.long) for count in self.lengths])
            if atom_indices is None
            else atom_indices
        )
        args: list[Any] = [features.float(), indices]
        if discrete is not None:
            args.append(discrete)
        elif getattr(model, "discrete", None) and len(model.discrete) > 0:
            raise ValueError("projector requires discrete atom features")
        extra: dict[str, Any] = {}
        if getattr(model, "needs_side", False):
            if side is None:
                raise ValueError("projector requires side features")
            extra["side"] = side
        if getattr(model, "needs_counts", False):
            extra["counts"] = torch.tensor(self.lengths, dtype=torch.long) if counts is None else counts
        with torch.inference_mode():
            payload = model(*args, **extra)
        if payload.shape[0] != self.payload_tokens:
            raise ValueError(f"projected {payload.shape[0]} rows, expected {self.payload_tokens}")
        embeds = text.clone()
        offset = 0
        for start, count in self.spans:
            embeds[start : start + count] = payload[offset : offset + count].to(embeds.dtype)
            offset += count
        buffer = io.BytesIO()
        torch.save(embeds.contiguous(), buffer)
        return {
            **decoding,
            "prompt_embeds": base64.b64encode(buffer.getvalue()).decode(),
            "stop_token_ids": self.stop_token_ids,
            "skip_special_tokens": False,
        }

    def load(self) -> tuple[Any, Any]:
        """Load the projector and the needed text embedding rows once."""
        with self._lock:
            return self._model_and_text()

    def _model_and_text(self) -> tuple[Any, Any]:
        if self._model is None:
            from safetensors import safe_open
            from safetensors.torch import load_file
            import torch

            spec = importlib.util.spec_from_file_location("modeling_projector", self.projector_code)
            if spec is None or spec.loader is None:
                raise ImportError(self.projector_code)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.build(self.config["projector"], self.config["output_dim"])
            model.load_state_dict(load_file(str(self.projector_dir / self.config["weights"])), strict=True)
            needed = set(self.ids)
            if self.embedding_rows:
                saved = load_file(str(self.embedding_rows))
                table = dict(zip(saved["ids"].tolist(), saved["rows"], strict=True))
                rows = {index: table[index][None] for index in needed}
            else:
                index = json.loads((self.base_model / "model.safetensors.index.json").read_text())["weight_map"]
                key = next(name for name in index if name.endswith("embed_tokens.weight"))
                with safe_open(str(self.base_model / index[key]), framework="pt", device="cpu") as weights:
                    rows = {i: weights.get_slice(key)[i : i + 1] for i in needed}
            self._text = torch.cat([rows[i] for i in self.ids])
            self._model = model.requires_grad_(False).eval()
        return self._model, self._text
