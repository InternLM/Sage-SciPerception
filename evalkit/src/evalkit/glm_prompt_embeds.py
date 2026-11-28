"""GLM chat prompt with a scientific projector payload, encoded as vLLM `prompt_embeds`.

The prefix follows the historical training and evaluation layout: checkpoint system text, one user turn
`<payload name>:\\n<payload vectors>\\n\\nQuestion: <question>`, the chat template with the checkpoint's
template arguments and the generation prompt. Payload vectors replace placeholder rows in the text
embeddings. Needs torch, transformers and safetensors at run time; scoring never imports this module.
"""

import base64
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


class GlmProjectorPrompt:
    def __init__(self, base_model: Path, projector: Path, projector_code: Path, question: str, payload_tokens: int,
                 *, embedding_rows: Path | None = None) -> None:
        from transformers import AutoTokenizer

        self.config = json.loads((projector / "config.json").read_text())
        self.projector_dir, self.projector_code = projector, projector_code
        self.base_model, self.embedding_rows = base_model, embedding_rows
        spec = self.config["prompt"]
        messages = [{"role": "system", "content": spec["system"]},
                    {"role": "user", "content": f"{spec['names'][0][0]}:\n{MARKER}\n\nQuestion: {question}"}]
        tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             **spec["template_kwargs"])
        before, after = text.split(MARKER)
        prefix = tokenizer(before, add_special_tokens=False)["input_ids"]
        suffix = tokenizer(after, add_special_tokens=False)["input_ids"]
        self.start, self.payload_tokens = len(prefix), payload_tokens
        self.ids = [*prefix, *[tokenizer.pad_token_id or 0] * payload_tokens, *suffix]
        self.template = tokenizer.decode(prefix) + "<payload>" + tokenizer.decode(suffix)
        language = json.loads((base_model / "config.json").read_text())
        eos = language.get("text_config", language)["eos_token_id"]
        self.stop_token_ids = eos if isinstance(eos, list) else [eos]
        self._model: Any = None
        self._text: Any = None
        self._lock = threading.Lock()

    def identity(self) -> dict[str, Any]:
        """Model part of a run identity: prompt token IDs, the text embedding rows used, projector weights
        and code, and the base revision named by the checkpoint."""
        import torch

        _, text = self.load()
        rows = text.contiguous().view(-1).view(torch.int16).numpy().tobytes()
        return {"adapter": "glm-projector-prompt-embeds", "base_model": self.config["base_model"],
                "prompt_ids_sha256": hashlib.sha256(json.dumps(self.ids).encode()).hexdigest(),
                "text_embeddings_sha256": hashlib.sha256(rows).hexdigest(),
                "projector_sha256": file_sha256(self.projector_dir / self.config["weights"]),
                "projector_code_sha256": file_sha256(self.projector_code)}

    def body(self, features: Any, **decoding: Any) -> dict[str, Any]:
        """Completions request body for one object's encoder states [payload_tokens, feature_dim]."""
        import torch

        model, text = self.load()
        with torch.inference_mode():
            payload = model(features.float(), torch.arange(len(features)))
        embeds = text.clone()
        embeds[self.start:self.start + self.payload_tokens] = payload.to(embeds.dtype)
        buffer = io.BytesIO()
        torch.save(embeds.contiguous(), buffer)
        return {**decoding, "prompt_embeds": base64.b64encode(buffer.getvalue()).decode(),
                "stop_token_ids": self.stop_token_ids, "skip_special_tokens": False}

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
                    rows = {i: weights.get_slice(key)[i:i + 1] for i in needed}
            self._text = torch.cat([rows[i] for i in self.ids])
            self._model = model.requires_grad_(False).eval()
        return self._model, self._text
