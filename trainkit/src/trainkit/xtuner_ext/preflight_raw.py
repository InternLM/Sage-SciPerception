"""Compatibility entry points for pure-raw SciTS preflight (no feature cache)."""

from pathlib import Path
from typing import Any

from trainkit.xtuner_ext import packing, preflight


def token_report(
    manifest: Path, split: str, tokenizer: Any, prompt: dict[str, Any], pack_max_lengths: tuple[int, ...]
) -> dict[str, Any]:
    return preflight.token_report(manifest, split, tokenizer, prompt, pack_max_lengths, raw=True)


def pack_report(
    manifest: Path, split: str, tokenizer: Any, prompt: dict[str, Any], cache_dir: Path,
    pack_max_lengths: tuple[int, ...], global_batch_sizes: tuple[int, ...], total_epoch: int,
    pack_chunk_size: int, sp_size: int = 1,
) -> dict[str, Any]:
    return preflight.pack_report(
        manifest, split, tokenizer, prompt, cache_dir, pack_max_lengths, global_batch_sizes, total_epoch,
        sp_size=sp_size, pack_chunk_size=pack_chunk_size, raw=True,
    )


def collate_check(
    manifest: Path, split: str, tokenizer: Any, prompt: dict[str, Any], cache_dir: Path,
    pack_max_length: int, pack_chunk_size: int,
) -> dict[str, Any]:
    return preflight.collate_check(
        manifest, split, tokenizer, prompt, cache_dir, pack_max_length, pack_chunk_size=pack_chunk_size, raw=True
    )


def run(
    manifest: Path, split: str, model_path: Path, projector_config: Path, work_dir: Path,
    pack_max_lengths: tuple[int, ...], global_batch_sizes: tuple[int, ...],
    pack_max_length: int, global_batch_size: int, total_epoch: int = 1, sp_size: int = 1,
    pack_chunk_size: int = packing.PACK_CHUNK_SIZE,
) -> dict[str, Any]:
    return preflight.run(
        manifest, split, model_path, projector_config, work_dir, pack_max_lengths, global_batch_sizes,
        pack_max_length, global_batch_size, total_epoch, sp_size, pack_chunk_size, raw=True,
    )
