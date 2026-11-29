"""NEU06 projector SFT recipe without Torch: prompt layout, supervision mask and length statistics.

`encode` reproduces the released checkpoint's prompt and supervision mask: the checkpoint system
text, one user turn `<payload name>:\\n<payload rows>\\n\\nQuestion: <question>`, the generation
prompt, then the assistant continuation as the only supervised span. The manifest, the split rows
and the frozen feature cache are read through `trainkit.dataset`, which reads the
`sage-training-data-v1` format. XTuner owns tokenization caching, packing, the trainer and the
optimizer; these functions only build one sample.
"""

from typing import Any, Protocol

import numpy as np

from evalkit.glm_prompt_embeds import MARKER

IGNORE_INDEX = -100
# The recipe's LR warmup fraction; the preflight turns it into a step count.
WARMUP_RATIO = 0.1


class Tokenizer(Protocol):
    eos_token_id: int | None
    pad_token_id: int | None

    def __call__(self, text: str, add_special_tokens: bool = ...) -> Any: ...

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...


def payload_messages(row: dict[str, Any], prompt: dict[str, Any], objects: int) -> list[dict[str, str]]:
    """Checkpoint system text plus one user turn with a payload marker per scientific object."""
    system = prompt["system"] if prompt.get("override_row_system") else row.get("system", prompt["system"])
    names = prompt["names"][objects - 1]
    if len(names) != objects:
        raise ValueError(f"prompt names {names} do not cover {objects} objects")
    body = "\n".join(f"{name}:\n{MARKER}" for name in names)
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{body}\n\nQuestion: {row['question']}"}]


def encode(tokenizer: Tokenizer, row: dict[str, Any], prompt: dict[str, Any],
           lengths: list[int]) -> dict[str, Any]:
    """Token ids, labels and payload spans of one training row.

    Payload rows occupy `lengths[i]` placeholder positions, which the projector output replaces at
    run time. Labels supervise the assistant continuation only, terminated by EOS.
    """
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError(f"every scientific object needs at least one payload row: {lengths}")
    messages = payload_messages(row, prompt, len(lengths))
    options = prompt["template_kwargs"]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
    pieces = prefix.split(MARKER)
    if len(pieces) != len(lengths) + 1:
        raise ValueError("chat template did not preserve one payload marker per object")

    placeholder = tokenizer.pad_token_id or 0
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    for position, piece in enumerate(pieces):
        ids.extend(tokenizer(piece, add_special_tokens=False)["input_ids"])
        if position < len(lengths):
            spans.append((len(ids), lengths[position]))
            ids.extend([placeholder] * lengths[position])

    think = row.get("think", "") if prompt.get("include_reasoning", True) else ""
    assistant = {"role": "assistant", "content": row["answer"], "reasoning_content": think}
    full = tokenizer.apply_chat_template([*messages, assistant], tokenize=False,
                                         add_generation_prompt=False, **options)
    if not full.startswith(prefix):
        raise ValueError("training template does not preserve the generation prefix")
    target = list(tokenizer(full[len(prefix):], add_special_tokens=False)["input_ids"])
    if tokenizer.eos_token_id is None:
        raise ValueError("the tokenizer has no EOS token; the supervised span would never terminate")
    if not target or target[-1] != tokenizer.eos_token_id:
        target.append(tokenizer.eos_token_id)
    return {"input_ids": [*ids, *target], "labels": [IGNORE_INDEX] * len(ids) + target,
            "payload_spans": spans, "prompt_tokens": len(ids), "target_tokens": len(target)}


def length_report(lengths: list[int], supervised: list[int], payload: list[int],
                  pack_max_lengths: tuple[int, ...]) -> dict[str, Any]:
    """Token statistics of a split and the pack count each candidate pack length implies.

    `packs` is the ideal lower bound `ceil(total / pack_max_length)`; XTuner's own packing is the
    authority and is measured separately, so this is only a sanity reference.
    """
    values = np.asarray(lengths, dtype=np.int64)
    if not len(values):
        raise ValueError("no samples to report")
    total = int(values.sum())
    return {
        "samples": len(values), "tokens": total, "supervised_tokens": int(sum(supervised)),
        "payload_tokens": int(sum(payload)),
        "length": {"min": int(values.min()), "max": int(values.max()), "mean": round(float(values.mean()), 2),
                   "p50": int(np.percentile(values, 50)), "p99": int(np.percentile(values, 99))},
        "ideal_packs": {str(cap): -(-total // cap) for cap in pack_max_lengths},
    }


def step_plan(packs: int, sampled_packs: int, global_batch_size: int, total_epoch: int,
              pack_max_length: int, sp_size: int, warmup_ratio: float = WARMUP_RATIO) -> dict[str, Any]:
    """Steps, warmup and per-rank tokens, given what the native sampler already decided.

    `sampled_packs` is the sampler's own length, so the tail-pack policy is not re-derived here.
    Sequence parallelism splits one pack across its ranks and changes nothing else.
    """
    if sp_size < 1 or pack_max_length % sp_size:
        raise ValueError(f"pack_max_length {pack_max_length} is not divisible by sp_size {sp_size}")
    steps_per_epoch = sampled_packs // global_batch_size
    total_step = steps_per_epoch * total_epoch
    return {
        "packs": packs,
        "sampled_packs": sampled_packs,
        "dropped_tail_packs": packs - sampled_packs,
        "steps_per_epoch": steps_per_epoch,
        "total_step": total_step,
        "warmup_steps": int(warmup_ratio * total_step),
        "tokens_per_step": pack_max_length * global_batch_size,
        "sp_size": sp_size,
        "tokens_per_rank_per_micro_batch": pack_max_length // sp_size,
    }
