"""The one packing recipe the NEU06 training run and its preflight share.

`dataloader_config` is the object the recipe hands to `TrainerConfig`. The preflight does not
rebuild those settings: it takes the same object and asks XTuner for the dataset, the sampler and
the collator through `packed_dataset`, `sampler` and `collator`, so a measured pack count, step
count or collate check cannot describe a configuration the run would not use.

Two upstream defaults differ between the two entry points and silently move the pack count, so
neither is restated here: `pack_extra_buffer_size` is 100 on `DataloaderConfig` but 1000 on
`ExpandSoftPackDataset`, and `pack_chunk_size` is 10000 upstream while this recipe packs at
100000. Both are read back off the config instead. `SEED` is the `TrainerConfig.seed` the verified
runs used; the trainer passes that one value to both the packer's shuffle and the sampler's order,
and the recipe now states it explicitly instead of leaning on the upstream default.

`pack_chunk_size` is the one sizing knob a caller may override: upstream packs each chunk of that
many rows independently, so a split with fewer rows than the global batch can be packed one row per
pack instead of into a single pack the sampler would then drop. The recipe's default stays 100000
and the per-rank sequence length is unaffected.
"""

from functools import partial
from pathlib import Path
from typing import Any

from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig, build_datasets
from xtuner.v1.datasets.packing import ExpandSoftPackDataset

from trainkit import dataset as scip_dataset
from trainkit import neu06
from trainkit.xtuner_ext.data import SciPayloadTokenizeFnConfig

SEED = 42
COLLATOR = "trainkit.xtuner_ext.collator.sci_payload_collator"
PACK_LEVEL = "soft"
PACK_CHUNK_SIZE = 100_000
PACK_WORKERS = 4
NUM_WORKERS = 4
GLOBAL_PACK = True
GROUP_BY_LENGTH = True
# Drop the tail pack instead of padding the last batch with repeated packs: one epoch must visit
# every sample at most once.
ROUND_UP = False
# The recipe's `SCIP_SP_SIZE` default; the preflight reports whichever value it was given.
SP_SIZE = 8
# The step arithmetic and this ratio live in the Torch-free layer, which the recipe's LR schedule
# and the preflight's warmup step count both read.
WARMUP_RATIO = neu06.WARMUP_RATIO


def dataset_config_list(manifest: Path, split: str, prompt: dict[str, Any], pack_max_length: int,
                        cache_dir: Path) -> list[dict[str, Any]]:
    """Every JSONL file of the split, bound to this export's frozen feature cache."""
    features = scip_dataset.feature_cache(manifest).directory
    tokenize_fn = SciPayloadTokenizeFnConfig(features=features, prompt=prompt)
    return [{
        "dataset": DatasetConfig(
            name=f"scip-neu06-{split}",
            class_name="JsonlDataset",
            anno_path=str(path),
            enable_sequential_sampler=True,
            cache_tag=f"scip-neu06-{pack_max_length}",
            cache_dir=str(cache_dir),
        ),
        "tokenize_fn": tokenize_fn,
    } for path in scip_dataset.split_files(manifest, split)]


def dataloader_config(manifest: Path, split: str, prompt: dict[str, Any], pack_max_length: int,
                      cache_dir: Path,
                      pack_chunk_size: int = PACK_CHUNK_SIZE) -> DataloaderConfig:
    """The recipe's dataloader configuration; the preflight measures this exact object."""
    return DataloaderConfig(
        dataset_config_list=dataset_config_list(manifest, split, prompt, pack_max_length, cache_dir),
        collator=COLLATOR,
        pack_level=PACK_LEVEL,
        pack_max_length=pack_max_length,
        pack_chunk_size=pack_chunk_size,
        pack_workers=PACK_WORKERS,
        global_pack=GLOBAL_PACK,
        group_by_length=GROUP_BY_LENGTH,
        num_workers=NUM_WORKERS,
        round_up=ROUND_UP,
    )


def packed_dataset(config: DataloaderConfig, tokenizer: Any) -> ExpandSoftPackDataset:
    """Pack with the arguments `DataloaderConfig.build` would pass for `pack_level='soft'`."""
    if config.pack_level != PACK_LEVEL:
        raise ValueError(f"this recipe packs at {PACK_LEVEL!r}, not {config.pack_level!r}")
    datasets = build_datasets(config.dataset_config_list, tokenizer, tokenizer_hash=config.tokenizer_hash)
    return ExpandSoftPackDataset(
        datasets,
        pack_max_length=config.pack_max_length,
        pack_chunk_size=config.pack_chunk_size,
        pack_workers=config.pack_workers,
        global_pack=config.global_pack,
        pack_extra_buffer_size=config.pack_extra_buffer_size,
        seed=SEED,
    )


def sampler(config: DataloaderConfig, packed: ExpandSoftPackDataset, global_batch_size: int) -> Any:
    """The native length-grouped sampler the run uses, at one data-parallel rank."""
    from xtuner.v1.datasets.sampler import LengthGroupedSampler

    if not config.group_by_length:
        raise ValueError("this recipe groups by length; the sampler would not be LengthGroupedSampler")
    return LengthGroupedSampler(dataset=packed, dp_mesh=None, global_batch_size=global_batch_size,
                                seed=SEED, round_up=config.round_up)


def collator(config: DataloaderConfig) -> Any:
    """The collator partial `DataloaderConfig.build` binds, including its padding token."""
    return partial(config.build_collator(), pack_max_length=config.pack_max_length,
                   pack_to_max_length=config.pack_to_max_length,
                   padding_token_idx=config.pad_token_id if config.pad_token_id is not None else 0)


def sizing(config: DataloaderConfig, packed: ExpandSoftPackDataset, global_batch_size: int,
           total_epoch: int, sp_size: int = SP_SIZE) -> dict[str, Any]:
    """Steps and dropped tail packs, resolved through the native sampler rather than a formula.

    The sampler's world size only redistributes one step across data-parallel ranks: its
    `num_samples` is divisible by the per-rank micro batch, so the loader length it implies is
    `len(sampler) / micro_batch` at every data-parallel size. Measuring at one rank therefore gives
    the step count the 2x8 run reports.

    `sp_size` only splits a pack across the sequence-parallel ranks, so it changes the reported
    per-rank token count and nothing else. Pass the run's `SCIP_SP_SIZE` to describe that run.
    """
    grouped = sampler(config, packed, global_batch_size)
    plan = neu06.step_plan(len(packed), len(grouped), global_batch_size, total_epoch,
                           config.pack_max_length, sp_size, WARMUP_RATIO)
    return {
        "pack_max_length": config.pack_max_length,
        "global_batch_size": global_batch_size,
        "total_epoch": total_epoch,
        "round_up": config.round_up,
        "pack_chunk_size": config.pack_chunk_size,
        "pack_extra_buffer_size": config.pack_extra_buffer_size,
        "seed": SEED,
        **plan,
    }
