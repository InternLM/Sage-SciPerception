"""Standalone pure-PyTorch inference for the WeatherBench2 ERA5 synoptic regime projector (`weather-era5`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
import torch

MARKER = "\ufff0SAGE_PAYLOAD\ufff1"
QUESTION = (
    "Forecast the Euro-Atlantic 500 hPa synoptic circulation regime at +72 hours "
    "from this global 3D atmospheric grid state and scientific readout. "
    "Choose exactly one regime label: NAO+, NAO-, Atlantic Ridge, Scandinavian Blocking. "
    "Give brief reasoning and put the regime label in <answer>label</answer>."
)
DEFAULT_PROJECTOR_CODE = Path(__file__).resolve().parents[2] / "modeling_projector.py"


def load_projector(
    projector_dir: Path,
    projector_code: Path = DEFAULT_PROJECTOR_CODE,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    cfg = json.loads((projector_dir / "config.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("modeling_projector", projector_code)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load projector module from {projector_code}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.build(cfg["projector"], cfg["output_dim"])
    model.load_state_dict(load_file(str(projector_dir / cfg["weights"]), device="cpu"), strict=True)
    return model.to(torch.device(device)).requires_grad_(False).eval(), cfg


def load_sample_row(features_dir: Path, index: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.load(features_dir / "offsets.npy")
    nodes = np.load(features_dir / "nodes.npy")
    side_all = np.load(features_dir / "side.npy")
    start, end = int(offsets[index]), int(offsets[index + 1])
    states = torch.from_numpy(np.asarray(nodes[start:end], dtype=np.float32).copy())
    side = torch.from_numpy(np.repeat(side_all[index : index + 1].astype(np.float32), end - start, axis=0))
    return states, side


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, help="Local GLM-5.3-Flash-BF16 directory (not needed for --dry-run)")
    parser.add_argument("--projector", type=Path, required=True, help="Directory with config.json and weights")
    parser.add_argument("--projector-code", type=Path, default=DEFAULT_PROJECTOR_CODE)
    parser.add_argument("--features", type=Path, required=True, help="Directory with nodes.npy, offsets.npy, side.npy")
    parser.add_argument("--index", type=int, default=0, help="Object index to forecast")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    projector, cfg = load_projector(args.projector, args.projector_code, "cpu")
    states, side = load_sample_row(args.features, args.index)
    atom_indices = torch.arange(states.shape[0], dtype=torch.long)
    payload = projector(states, atom_indices, side=side)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "states_shape": list(states.shape),
                    "side_shape": list(side.shape),
                    "projected_shape": list(payload.shape),
                    "finite": bool(torch.isfinite(payload).all()),
                }
            )
        )
        return

    if args.base_model is None:
        raise ValueError("--base-model is required when --dry-run is not set")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompt_cfg = cfg["prompt"]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    obj_name = prompt_cfg["names"][0][0]
    messages = [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": f"{obj_name}:\n{MARKER}\n\nQuestion: {QUESTION}"},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **prompt_cfg.get("template_kwargs", {})
    )
    before, after = rendered.split(MARKER)
    prefix_ids = tokenizer(before, add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(after, add_special_tokens=False)["input_ids"]

    lm = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    embed = lm.get_input_embeddings()
    dev = embed.weight.device
    pre_emb = embed(torch.tensor(prefix_ids, device=dev))
    suf_emb = embed(torch.tensor(suffix_ids, device=dev))
    inputs_embeds = torch.cat([pre_emb, payload.to(device=dev, dtype=pre_emb.dtype), suf_emb], dim=0).unsqueeze(0)
    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=dev)

    out_ids = lm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )
    print(tokenizer.decode(out_ids[0], skip_special_tokens=False))


if __name__ == "__main__":
    main()
