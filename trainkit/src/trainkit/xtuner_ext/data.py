"""XTuner tokenize function for `sage-training-data-v1` rows with a frozen scientific payload.

One `sage-training-data-v1` row becomes one XTuner sample: `input_ids` with payload placeholders, `labels`
supervising the assistant continuation, `mm_token_type_ids` marking the placeholder positions with
`PAYLOAD_MODALITY`, the row's frozen encoder states in `pixel_values` and the per-object state
counts in `num_img_tokens`. XTuner owns length caching, packing, the sampler and the dataloader.
The native `SequenceContext` carries all four fields through packing and the sequence-parallel
split unchanged, so no upstream plumbing changes.
"""

import hashlib
import inspect
from pathlib import Path
from typing import Annotated, Any

from cyclopts import Parameter
import numpy as np
from pydantic import BaseModel, ConfigDict
import torch
from xtuner.v1.datasets.data_item import CacheItem, Glm53VLDataItem
from xtuner.v1.datasets.utils import (
    CachableTokenizeFunction,
    tokenizer_xxhash,
    with_proxy_attention_flops,
)

from trainkit import neu06
from trainkit.dataset import FeatureCache

PAYLOAD_MODALITY = 1
TRANSPORT_DTYPE = torch.float16


class SciPayloadTokenizeFunction(CachableTokenizeFunction[Glm53VLDataItem]):
    """Tokenize one scientific SFT row against a frozen feature cache."""

    def __init__(self, tokenizer: Any, features: Path, prompt: dict[str, Any],
                 tokenizer_hash: str | None = None) -> None:
        super().__init__(tokenizer)
        self.prompt = prompt
        self.features_path = Path(features)
        self._tokenizer_hash = tokenizer_hash
        self._cache: FeatureCache | None = None
        self._hash: str | None = None

    @property
    def features(self) -> FeatureCache:
        # Opened lazily so forked dataloader workers map the cache themselves.
        if self._cache is None:
            self._cache = FeatureCache(self.features_path)
        return self._cache

    @with_proxy_attention_flops
    def __call__(self, item: dict[str, Any], **kwargs: Any) -> Glm53VLDataItem | CacheItem:
        lengths = self.features.lengths(item)
        encoded = neu06.encode(self.tokenizer, item, self.prompt, lengths)
        num_tokens = len(encoded["input_ids"])
        if self.state == "cache":
            return CacheItem(num_tokens=num_tokens)

        modality = torch.zeros((1, num_tokens), dtype=torch.long)
        for start, length in encoded["payload_spans"]:
            modality[0, start:start + length] = PAYLOAD_MODALITY
        states = np.concatenate([self.features.states(index) for index in item["array_index"]])
        return Glm53VLDataItem(
            input_ids=encoded["input_ids"],
            labels=encoded["labels"],
            num_tokens=num_tokens,
            num_imgs=[len(lengths)],
            num_img_tokens=lengths,
            mm_token_type_ids=modality,
            pixel_values=torch.from_numpy(states).to(TRANSPORT_DTYPE),
        )

    def hash(self) -> str:
        if self._hash is None:
            tokenizer_hash = self._tokenizer_hash or tokenizer_xxhash(self.tokenizer)[:16]
            parts = (repr(sorted(self.prompt.items())), str(self.features_path),
                     inspect.getsource(neu06.encode), inspect.getsource(type(self).__call__))
            digest = hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]
            self._hash = f"{tokenizer_hash}_{digest}"
        return self._hash


class SciPayloadTokenizeFnConfig(BaseModel):
    model_config = ConfigDict(title="Scientific payload tokenize function", extra="forbid")
    features: Annotated[Path, Parameter(group="tokenize_fn")]
    prompt: Annotated[dict[str, Any], Parameter(group="tokenize_fn")]

    def build(self, tokenizer: Any, tokenizer_hash: str | None = None, anno_name: str | None = None,
              **kwargs: Any) -> SciPayloadTokenizeFunction:
        return SciPayloadTokenizeFunction(tokenizer, self.features, self.prompt, tokenizer_hash=tokenizer_hash)
