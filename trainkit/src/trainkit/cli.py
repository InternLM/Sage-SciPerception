"""Console entry point for TrainKit."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

PACK_MAX_LENGTHS = "4096,8192,16384,32768,65536"
GLOBAL_BATCH_SIZES = "1,2,4,8,16,32"
# The sizing the established NEU06 runs use; the candidates above stay available for new data.
PACK_MAX_LENGTH = 16384
GLOBAL_BATCH_SIZE = 2


def sizes(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(","))


def main() -> None:
    parser = argparse.ArgumentParser(prog="scip-train", description="Train scientific projectors.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('trainkit')}")
    commands = parser.add_subparsers(dest="command")

    preflight = commands.add_parser("neu06-preflight",
                                    help="measure NEU06 tokens, XTuner packing and collate alignment")
    preflight.add_argument("--manifest", type=Path, required=True, help="sage-training-data-v1 dataset.json")
    preflight.add_argument("--model", type=Path, required=True, help="GLM-5.3-Flash checkpoint directory")
    preflight.add_argument("--projector-config", type=Path, required=True, help="released projector config.json")
    preflight.add_argument("--work-dir", type=Path, required=True)
    preflight.add_argument("--split", default="train")
    # The configured run: resolved through the native sampler into the official step count.
    preflight.add_argument("--pack-max-length", type=int, default=PACK_MAX_LENGTH)
    preflight.add_argument("--global-batch-size", type=int, default=GLOBAL_BATCH_SIZE)
    preflight.add_argument("--total-epoch", type=int, default=1)
    # Sequence parallelism only splits a pack across ranks; it is reported, not re-derived.
    preflight.add_argument("--sp-size", type=int, default=None,
                           help="SCIP_SP_SIZE of the run being sized (default: the recipe's default)")
    # Upstream packs each chunk of this many rows on its own; 1 puts every row in its own pack.
    preflight.add_argument("--pack-chunk-size", type=int, default=None,
                           help="SCIP_PACK_CHUNK_SIZE of the run being sized "
                                "(default: the recipe's default)")
    # Candidate sizings, measured under the same packing recipe.
    preflight.add_argument("--pack-max-lengths", type=sizes, default=sizes(PACK_MAX_LENGTHS))
    preflight.add_argument("--global-batch-sizes", type=sizes, default=sizes(GLOBAL_BATCH_SIZES))

    args = parser.parse_args()
    if args.command != "neu06-preflight":
        parser.print_help()
        return

    from trainkit.xtuner_ext import packing
    from trainkit.xtuner_ext import preflight as runner

    report = runner.run(args.manifest, args.split, args.model, args.projector_config, args.work_dir,
                        args.pack_max_lengths, args.global_batch_sizes, args.pack_max_length,
                        args.global_batch_size, args.total_epoch,
                        args.sp_size if args.sp_size is not None else packing.SP_SIZE,
                        args.pack_chunk_size if args.pack_chunk_size is not None
                        else packing.PACK_CHUNK_SIZE)
    keys = ("manifest_revision", "tokens", "packing", "sizing", "collate")
    print(json.dumps({key: report[key] for key in keys}, indent=2, ensure_ascii=False))
