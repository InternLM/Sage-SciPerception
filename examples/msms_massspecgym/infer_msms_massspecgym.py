"""Standalone pure-PyTorch inference for MassSpecGym MS/MS isomer identification (`msms-massspecgym`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
import torch

LABELS = ("A", "B", "C", "D", "E", "F", "G", "H")
PLACEHOLDER_TOKEN_ID = 151343
DEFAULT_PROJECTOR_CODE = Path(__file__).resolve().parents[2] / "modeling_projector.py"


def load_projector(
    projector_dir: Path,
    modeling_code: Path = DEFAULT_PROJECTOR_CODE,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("modeling_projector", modeling_code)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load projector module from {modeling_code}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = json.loads((projector_dir / "config.json").read_text(encoding="utf-8"))
    proj = mod.build(cfg["projector"], cfg["output_dim"])
    proj.load_state_dict(load_file(str(projector_dir / cfg["weights"]), device="cpu"), strict=True)
    return proj.to(torch.device(device)).requires_grad_(False).eval(), cfg


def load_sample_row(sample_features: Path, row: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    nodes = np.load(sample_features / "nodes.npy")
    offsets = np.load(sample_features / "offsets.npy")
    side_arr = np.load(sample_features / "side.npy")
    start, stop = int(offsets[row]), int(offsets[row + 1])
    return torch.from_numpy(nodes[start:stop].copy()), torch.from_numpy(side_arr[row].copy())


def format_question(sample: dict[str, Any]) -> str:
    ce = sample.get("collision_energy") or "unknown"
    cands = "\n".join(f"{label}: {sample['candidates'][label]}" for label in LABELS)
    return (
        "Identify the molecular structure matching the supplied MS/MS peak representation and scientific readout "
        "from the 8 isomeric candidate SMILES sharing the same molecular formula. "
        "Give brief reasoning and put the chosen letter (A-H) in <answer>X</answer>.\n\n"
        f"Formula: {sample['formula']} | Precursor m/z: {sample['precursor_mz']:.4f} | Adduct: {sample['adduct']} | "
        f"Instrument: {sample.get('instrument_type', 'Unknown')} | Collision energy: {ce}\n\n"
        f"Candidates:\n{cands}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-features", type=Path, help="Precomputed sage-training-data-v1 features/ directory")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--sample", type=Path, help="JSON with precursor_mz, peaks, formula, adduct, candidates")
    parser.add_argument("--dreams-ckpt", type=Path, help="Path to DreaMS ssl_model.ckpt")
    parser.add_argument("--readout-ckpt", type=Path, help="Path to readout.pt")
    parser.add_argument("--standardization", type=Path, help="Path to standardization.json")
    parser.add_argument("--projector-dir", type=Path, required=True, help="Directory with config.json and weights")
    parser.add_argument("--projector-code", type=Path, default=DEFAULT_PROJECTOR_CODE)
    parser.add_argument("--base-model", type=Path, help="Local GLM-5.3-Flash-BF16 directory (omitted in --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Run projector forward pass on CPU without LLM")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    result: dict[str, Any] = {}
    if args.sample_features is not None:
        tokens, side = load_sample_row(args.sample_features, args.row)
    else:
        if (
            args.sample is None
            or args.dreams_ckpt is None
            or args.readout_ckpt is None
            or args.standardization is None
        ):
            raise ValueError(
                "Pass either --sample-features or all of --sample, --dreams-ckpt, --readout-ckpt, --standardization"
            )
        from examples.msms_massspecgym.dreams_features import (
            MassSpecReadout,
            encode_msms_example,
            load_dreams_backbone,
        )

        sample = json.loads(args.sample.read_text(encoding="utf-8"))
        backbone, cfg = load_dreams_backbone(args.dreams_ckpt)
        backbone.to(device).eval()
        rckpt = torch.load(args.readout_ckpt, map_location="cpu", weights_only=True)
        readout = MassSpecReadout(cfg["d_model"], dropout=float(rckpt["dropout"])).to(device)
        readout.load_state_dict(rckpt["head_state"], strict=True)
        readout.eval()
        std_stats = json.loads(args.standardization.read_text(encoding="utf-8"))
        tokens, side = encode_msms_example(
            backbone,
            readout,
            float(rckpt["temperature"]),
            std_stats,
            float(sample["precursor_mz"]),
            sample["peaks"],
            sample["candidates"],
            device=device,
        )
        result["question"] = format_question(sample)

    projector, pcfg = load_projector(args.projector_dir, args.projector_code, device)
    with torch.inference_mode():
        atom_idx = torch.arange(len(tokens), dtype=torch.long, device=device)
        side_exp = side.unsqueeze(0).expand(len(tokens), -1).to(device=device, dtype=torch.float32)
        proj_embeds = projector(tokens.to(device=device, dtype=torch.float32), atom_idx, side=side_exp)

    result.update(
        {
            "peak_tokens_shape": list(tokens.shape),
            "projected_embeds_shape": list(proj_embeds.shape),
            "projected_embeds_finite": bool(torch.isfinite(proj_embeds).all()),
            "projected_embeds_l2_norm": round(float(proj_embeds.norm().item()), 4),
            "readout_probs": {label: round(float(prob), 4) for label, prob in zip(LABELS, side.tolist(), strict=True)},
            "readout_top1": LABELS[int(side.argmax())],
        }
    )
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return

    if args.base_model is None:
        raise ValueError("--base-model is required unless --dry-run is set")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    )
    prompt_cfg = pcfg["prompt"]
    name = prompt_cfg["names"][0][0]
    question = result.get("question", "Identify the matching isomer (A-H) and return <answer>X</answer>.")
    user_text = f"{name}: <|begin_of_image|>{'<|image|>' * len(tokens)}<|end_of_image|>\n\n{question}"
    messages = [{"role": "system", "content": prompt_cfg["system"]}, {"role": "user", "content": user_text}]
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **prompt_cfg.get("template_kwargs", {})
    )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    embeds = model.get_input_embeddings()(input_ids)
    mask = input_ids[0] == PLACEHOLDER_TOKEN_ID
    if int(mask.sum()) != len(proj_embeds):
        raise ValueError(f"Placeholder count {int(mask.sum())} != projected tokens {len(proj_embeds)}")
    embeds[0, mask] = proj_embeds.to(device=embeds.device, dtype=embeds.dtype)
    with torch.inference_mode():
        out = model.generate(inputs_embeds=embeds, max_new_tokens=args.max_new_tokens, do_sample=False)
    print(tokenizer.decode(out[0], skip_special_tokens=False))


if __name__ == "__main__":
    main()
