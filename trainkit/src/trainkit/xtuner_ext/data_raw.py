"""Pure-raw SciTS tokenization: online FP32 signals, never cached encoder features."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Annotated, Any

from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict
import torch
from xtuner.v1.datasets.data_item import CacheItem, Glm53VLDataItem
from xtuner.v1.datasets.utils import (
    CachableTokenizeFunction,
    tokenizer_xxhash,
    with_proxy_attention_flops,
)

from trainkit import prompt as prompt_lib
from trainkit.scits import raw_signal_path, read_raw_manifest
from trainkit.xtuner_ext.data import PAYLOAD_MODALITY


class SciTSRawTokenizeFunction(CachableTokenizeFunction[Glm53VLDataItem]):
    """Load one FP32 [T,C] signal and construct exactly its computed payload length."""

    def __init__(
        self, tokenizer: Any, manifest: Path, prompt: dict[str, Any], tokenizer_hash: str | None = None
    ) -> None:
        super().__init__(tokenizer)
        self.manifest = Path(manifest)
        self.spec = read_raw_manifest(self.manifest)
        self.prompt = prompt
        self.max_time_points = int(self.spec["max_time_points"])
        self._tokenizer_hash = tokenizer_hash
        self._hash: str | None = None

        # Raw-only imports: features-mode TrainKit never imports or initializes the encoder tree.
        from trainkit.ts_encoder.encoder import TimeSeriesEncoderConfig, encoder_output_length

        self._length_config = TimeSeriesEncoderConfig.from_json(
            Path(self.spec["encoder"]["package"]) / "config.json"
        )
        self._encoder_output_length = encoder_output_length

    @with_proxy_attention_flops
    def __call__(self, item: dict[str, Any], **kwargs: Any) -> Glm53VLDataItem | CacheItem:
        if self.state == "cache":
            raw_length = int(item["raw_length"])
            source_raw_length = int(item["source_raw_length"])
            if (
                raw_length <= 0
                or source_raw_length < raw_length
                or raw_length != min(source_raw_length, self.max_time_points)
                or int(item["channels"]) <= 0
                or self._encoder_output_length(
                    raw_length,
                    chunk_size=self._length_config.chunk_size,
                    chunk_step=self._length_config.chunk_step,
                    max_length=self.max_time_points,
                )
                != int(item["num_encoder_states"])
            ):
                raise ValueError(
                    f"raw metadata does not match encoder length contract: {item.get('source_path')}"
                )
            lengths = [int(item["num_encoder_states"])]
            encoded = prompt_lib.encode(self.tokenizer, item, self.prompt, lengths)
            return CacheItem(num_tokens=len(encoded["input_ids"]), num_img_tokens=lengths)

        from trainkit.ts_encoder.signals import load_signal

        path = raw_signal_path(self.manifest, item)
        signal = load_signal(
            path,
            sampling_rate=item["sampling_rate"],
            max_time_points=self.max_time_points,
        )
        if signal.values.dtype != torch.float32:
            raise TypeError(f"raw signal {path} is {signal.values.dtype}, expected FP32")
        expected_states = self._encoder_output_length(
            signal.length,
            chunk_size=self._length_config.chunk_size,
            chunk_step=self._length_config.chunk_step,
            max_length=self.max_time_points,
        )
        if (
            signal.length != item["raw_length"]
            or signal.raw_length != item["source_raw_length"]
            or signal.channels != item["channels"]
            or expected_states != item["num_encoder_states"]
        ):
            raise ValueError(f"raw metadata does not match the current signal contents: {path}")

        lengths = [expected_states]
        encoded = prompt_lib.encode(self.tokenizer, item, self.prompt, lengths)
        num_tokens = len(encoded["input_ids"])

        modality = torch.zeros((1, num_tokens), dtype=torch.long)
        for start, length in encoded["payload_spans"]:
            modality[0, start : start + length] = PAYLOAD_MODALITY
        return Glm53VLDataItem(
            input_ids=encoded["input_ids"],
            labels=encoded["labels"],
            num_tokens=num_tokens,
            num_imgs=[1],
            num_img_tokens=lengths,
            mm_token_type_ids=modality,
            raw_values=signal.values,
            raw_length=signal.length,
            raw_channels=signal.channels,
        )

    def hash(self) -> str:
        if self._hash is None:
            tokenizer_hash = self._tokenizer_hash or tokenizer_xxhash(self.tokenizer)[:16]
            digest_input = "\n".join(
                (
                    repr(sorted(self.prompt.items())),
                    self.spec["revision"],
                    inspect.getsource(prompt_lib.encode),
                    inspect.getsource(type(self).__call__),
                )
            )
            digest = hashlib.sha256(digest_input.encode()).hexdigest()[:32]
            self._hash = f"{tokenizer_hash}_{digest}"
        return self._hash


class SciTSRawTokenizeFnConfig(BaseModel):
    model_config = ConfigDict(title="Pure-raw SciTS tokenize function", extra="forbid")
    manifest: Annotated[Path, Parameter(group="tokenize_fn")]
    prompt: Annotated[dict[str, Any], Parameter(group="tokenize_fn")]

    def build(
        self,
        tokenizer: Any,
        tokenizer_hash: str | None = None,
        anno_name: str | None = None,
        **kwargs: Any,
    ) -> SciTSRawTokenizeFunction:
        return SciTSRawTokenizeFunction(tokenizer, self.manifest, self.prompt, tokenizer_hash=tokenizer_hash)
