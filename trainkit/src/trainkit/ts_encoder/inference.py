"""Raw time-series inference session for exported GLM-5.3-Flash encoder + projector checkpoints.

Supports both:
- vLLM serving via `--enable-prompt-embeds` (delegating prompt_embeds serialization to
  `evalkit.glm_prompt_embeds.GlmProjectorSession`), and
- Native HuggingFace `Glm5NextForConditionalGeneration` batched `inputs_embeds` preparation.

All signal loading, encoder forward and projector forward stay strictly in FP32 with TF32 disabled.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import threading
from typing import Any

import torch

from evalkit.glm_prompt_embeds import GlmProjectorSession, tokenize_payload_prefix
from trainkit import prompt as prompt_lib
from trainkit.ts_encoder.encoder import load_encoder_package
from trainkit.ts_encoder.signals import DEFAULT_MAX_TIME_POINTS, load_signal
from trainkit.xtuner_ext import projector as projector_lib


def _resolve_raw_checkpoint(checkpoint: Path) -> tuple[dict[str, Any], Path]:
    directory = Path(checkpoint)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    sci_inputs = config.get("scientific_inputs", {})
    training = config.get("training", {})
    input_mode = sci_inputs.get("input_mode") or training.get("input_mode")
    if input_mode != "raw":
        raise ValueError(f"{directory} is not a raw encoder/projector export (input_mode={input_mode!r})")
    encoder_rel = sci_inputs.get("encoder_package", "encoder")
    encoder_dir = (directory / encoder_rel).resolve()
    if not (encoder_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"raw checkpoint encoder weights not found under {encoder_dir}")
    return config, encoder_dir


def resolve_stop_token_ids(base_model: Path, tokenizer: Any | None = None) -> list[int]:
    """Read GLM/HF stop token IDs from base config.json, falling back to tokenizer EOS."""
    config_path = Path(base_model) / "config.json"
    if config_path.is_file():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        eos = text_cfg.get("eos_token_id")
        if isinstance(eos, int):
            return [eos]
        if isinstance(eos, list) and eos:
            return [int(item) for item in eos]
    if tokenizer is not None and tokenizer.eos_token_id is not None:
        eos = tokenizer.eos_token_id
        return [int(eos)] if isinstance(eos, int) else [int(item) for item in eos]
    raise ValueError(f"could not determine stop_token_ids from {base_model}")


class GlmRawTimeSeriesSession:
    """End-to-end FP32 raw-signal encoder + projector session for GLM-5.3-Flash exports."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        base_model: str | Path | None = None,
        projector_code: str | Path | None = None,
        embedding_rows: str | Path | None = None,
        device: str | torch.device = "cpu",
        max_time_points: int | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.config, self.encoder_dir = _resolve_raw_checkpoint(self.checkpoint)
        resolved_base = base_model or self.config.get("training", {}).get("base_model_path")
        if resolved_base is None:
            raise ValueError("base_model must be provided when checkpoint provenance has no base_model_path")
        self.base_model = Path(resolved_base)
        self.embedding_rows = Path(embedding_rows) if embedding_rows is not None else None
        self.projector_code = (
            Path(projector_code)
            if projector_code is not None
            else Path(__file__).resolve().parents[4] / "modeling_projector.py"
        )
        if projector_code is None and not self.projector_code.is_file():
            # Source and wheel installs may lack the standalone release wrapper.
            self.projector_code = Path(projector_lib.__file__)
        self.device = torch.device(device)
        configured_max = self.config.get("scientific_inputs", {}).get("max_time_points")
        self.max_time_points = int(max_time_points or configured_max or DEFAULT_MAX_TIME_POINTS)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.encoder = load_encoder_package(self.encoder_dir, device=self.device).eval()
        for name, param in self.encoder.named_parameters():
            if param.dtype != torch.float32:
                raise TypeError(f"raw inference requires FP32 encoder parameter {name}, got {param.dtype}")

        self.projector = projector_lib.build(self.config["projector"], int(self.config["output_dim"]))
        projector_lib.load_state(self.projector, projector_lib.read_state(self.checkpoint / self.config["weights"]))
        self.projector.to(device=self.device, dtype=torch.float32).requires_grad_(False).eval()
        self._vllm_session: GlmProjectorSession | None = None
        self._lock = threading.Lock()

    def load_raw_signal(
        self,
        signal: str | Path | torch.Tensor,
        *,
        sampling_rate: float | None = None,
    ) -> torch.Tensor:
        if isinstance(signal, torch.Tensor):
            if signal.ndim != 2 or signal.shape[0] <= 0 or signal.shape[1] <= 0:
                raise ValueError(f"raw signal tensor must have shape [T,C], got {tuple(signal.shape)}")
            values = signal[: self.max_time_points].to(dtype=torch.float32)
        else:
            loaded = load_signal(signal, sampling_rate=sampling_rate, max_time_points=self.max_time_points)
            values = loaded.values
        if values.dtype != torch.float32:
            raise TypeError(f"raw signal is {values.dtype}, expected FP32")
        if not torch.isfinite(values).all():
            raise ValueError("raw signal contains non-finite values")
        return values

    def encode_signals(self, signals: Sequence[torch.Tensor]) -> tuple[torch.Tensor, list[int]]:
        """Run the trained original FP32 encoder online and return concatenated valid features + lengths."""
        if not signals:
            raise ValueError("at least one raw signal is required")
        expected_lengths = self.encoder.output_lengths([int(signal.shape[0]) for signal in signals])
        gpu_signals = [signal.to(device=self.device, dtype=torch.float32) for signal in signals]
        with self._lock, torch.inference_mode(), torch.amp.autocast(device_type=self.device.type, enabled=False):
            output = self.encoder(time_series_signals=gpu_signals)
        output.validate()
        if output.encoder_features.dtype != torch.float32:
            raise TypeError(f"encoder output is {output.encoder_features.dtype}, expected FP32")
        actual_lengths = [int(value) for value in output.lengths.tolist()]
        if actual_lengths != expected_lengths:
            raise ValueError(f"encoder lengths {actual_lengths} != expected {expected_lengths}")
        features = torch.cat(
            [output.encoder_features[index, :length] for index, length in enumerate(actual_lengths)], dim=0
        )
        return features, actual_lengths

    def project_signals(self, signals: Sequence[torch.Tensor]) -> tuple[torch.Tensor, list[int]]:
        """Encode raw FP32 signals and project them to the language model embedding width."""
        features, lengths = self.encode_signals(signals)
        positions = torch.cat([torch.arange(length, dtype=torch.long, device=self.device) for length in lengths])
        with self._lock, torch.inference_mode(), torch.amp.autocast(device_type=self.device.type, enabled=False):
            payload = self.projector(features, positions, None)
        return payload, lengths

    def _get_vllm_session(self) -> GlmProjectorSession:
        with self._lock:
            if self._vllm_session is None:
                self._vllm_session = GlmProjectorSession(
                    self.base_model,
                    self.checkpoint,
                    self.projector_code,
                    embedding_rows=self.embedding_rows,
                )
            return self._vllm_session

    def vllm_request_body(
        self,
        signal: str | Path | torch.Tensor,
        *,
        question: str,
        sampling_rate: float | None = None,
        system: str | None = None,
        **decoding: Any,
    ) -> dict[str, Any]:
        """Build a vLLM `--enable-prompt-embeds` completions request body directly from a raw signal."""
        raw = self.load_raw_signal(signal, sampling_rate=sampling_rate)
        features, lengths = self.encode_signals([raw])
        session = self._get_vllm_session()
        return session.body(
            features.detach().cpu(),
            question=question,
            payload_tokens=lengths,
            system=system,
            **decoding,
        )

    def build_hf_batch(
        self,
        questions: Sequence[str],
        signals: Sequence[torch.Tensor],
        tokenizer: Any,
        embed_tokens: torch.nn.Module,
        *,
        device: torch.device | None = None,
        systems: Sequence[str | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Left-pad prompts and splice projected raw-signal vectors into native HF `inputs_embeds`."""
        if len(questions) != len(signals):
            raise ValueError(f"{len(questions)} questions != {len(signals)} signals")
        target_device = device or self.device
        prompt_spec = self.config["prompt"]
        payload, lengths = self.project_signals(signals)

        ids: list[list[int]] = []
        prompt_spans: list[tuple[int, int]] = []
        for index, (question, count) in enumerate(zip(questions, lengths, strict=True)):
            row: dict[str, Any] = {"question": question}
            if systems is not None and systems[index] is not None:
                row["system"] = systems[index]
            messages = prompt_lib.payload_messages(row, prompt_spec, 1)
            prefix = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **prompt_spec["template_kwargs"],
            )
            input_ids, sample_spans, _ = tokenize_payload_prefix(
                tokenizer,
                prefix,
                [count],
                numbering=bool(prompt_spec.get("atom_numbering", False)),
                numbering_start=int(prompt_spec.get("numbering_start", 0)),
            )
            if len(sample_spans) != 1:
                raise ValueError(f"raw inference expected one payload span, got {sample_spans}")
            ids.append(input_ids)
            prompt_spans.append(sample_spans[0])

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = resolve_stop_token_ids(self.base_model, tokenizer)[0]
        width = max(len(values) for values in ids)
        input_ids_tensor = torch.full((len(ids), width), int(pad_id), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids_tensor)
        spans: list[tuple[int, int]] = []
        for index, values in enumerate(ids):
            offset = width - len(values)
            input_ids_tensor[index, offset:] = torch.tensor(values, dtype=torch.long)
            attention_mask[index, offset:] = 1
            spans.append((offset + prompt_spans[index][0], lengths[index]))

        with torch.inference_mode():
            input_ids_dev = input_ids_tensor.to(target_device)
            attention_mask_dev = attention_mask.to(target_device)
            inputs_embeds = embed_tokens(input_ids_dev).clone()
            payload_dev = payload.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            offset = 0
            for index, (start, count) in enumerate(spans):
                inputs_embeds[index, start : start + count] = payload_dev[offset : offset + count]
                offset += count
        return input_ids_dev, attention_mask_dev, inputs_embeds, width
