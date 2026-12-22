"""Standalone pure-PyTorch inference for BBBC021 Microscopy Projector + GLM-5.3-Flash-BF16.

Loads a released `sage-projector-v1` microscopy projector (`config.json` + `projector.safetensors`),
projects 52 OpenPhenom multi-scale 3-channel FOV tokens (`nodes.npy` `[52, 384]`) together with the
calibrated 12-class scientific readout vector (`side.npy` `[12]`), splices the projected vectors into
the GLM-5.3-Flash-BF16 token embeddings at the payload marker span, and runs deterministic greedy
decoding in pure PyTorch (no vLLM required).
"""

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
CLASSES = (
    "Actin disruptors",
    "Aurora kinase inhibitors",
    "Cholesterol-lowering",
    "DNA damage",
    "DNA replication",
    "Eg5 inhibitors",
    "Epithelial",
    "Kinase inhibitors",
    "Microtubule destabilizers",
    "Microtubule stabilizers",
    "Protein degradation",
    "Protein synthesis",
)
QUESTION = (
    "Classify the Mechanism of Action (MoA) of this 3-channel MCF-7 fluorescence microscopy field of view "
    "(DNA/DAPI, F-actin, B-tubulin) using the supplied OpenPhenom cellular morphology profile and scientific readout. "
    f"Choose exactly one of these 12 MoA labels: {', '.join(CLASSES)}. "
    "Give brief reasoning and put the MoA label in <answer>label</answer>."
)
DEFAULT_PROJECTOR_CODE = Path(__file__).resolve().parents[2] / "modeling_projector.py"


def load_projector(
    projector_dir: Path,
    projector_code: Path = DEFAULT_PROJECTOR_CODE,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a released microscopy projector checkpoint strictly onto `device`."""
    cfg = json.loads((projector_dir / "config.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("modeling_projector", projector_code)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load projector module from {projector_code}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.build(cfg["projector"], cfg["output_dim"])
    model.load_state_dict(load_file(str(projector_dir / cfg["weights"]), device="cpu"), strict=True)
    return model.to(torch.device(device)).requires_grad_(False).eval(), cfg


def project_fov(
    projector: torch.nn.Module,
    states: torch.Tensor,
    side: torch.Tensor,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Project `[T, 384]` OpenPhenom tokens and `[12]` (or `[T, 12]`) side readout into LLM space."""
    dev = torch.device(device)
    n_tokens = int(states.shape[0])
    atom_indices = torch.arange(n_tokens, dtype=torch.long, device=dev)
    side_rep = side.unsqueeze(0).expand(n_tokens, -1) if side.ndim == 1 else side
    with torch.inference_mode():
        return projector(states.float().to(dev), atom_indices, side=side_rep.float().to(dev))


def build_inputs_embeds(
    tokenizer: Any,
    embed_tokens: torch.nn.Embedding,
    projector: torch.nn.Module,
    cfg: dict[str, Any],
    states: torch.Tensor,
    side: torch.Tensor,
    device: torch.device | str,
    question: str = QUESTION,
) -> torch.Tensor:
    """Splice projected microscopy tokens into the templated language-model embedding sequence."""
    dev = torch.device(device)
    prompt_cfg = cfg["prompt"]
    payload_name = prompt_cfg["names"][0][0]
    messages = [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": f"{payload_name}:\n{MARKER}\n\nQuestion: {question}"},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **prompt_cfg.get("template_kwargs", {})
    )
    before, after = rendered.split(MARKER)
    prefix_ids = tokenizer(before, add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(after, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        proj_embeds = project_fov(projector, states, side, dev)
        prefix_emb = embed_tokens(torch.tensor(prefix_ids, dtype=torch.long, device=dev))
        suffix_emb = embed_tokens(torch.tensor(suffix_ids, dtype=torch.long, device=dev))
        full = torch.cat([prefix_emb, proj_embeds.to(prefix_emb.dtype), suffix_emb], dim=0)
    return full.unsqueeze(0)


def load_sample_row(sample_features: Path, row: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Load `(states [T, D], side [C])` for one row from a `sage-training-data-v1` feature cache."""
    nodes = np.load(sample_features / "nodes.npy")
    offsets = np.load(sample_features / "offsets.npy")
    side_arr = np.load(sample_features / "side.npy")
    start, stop = int(offsets[row]), int(offsets[row + 1])
    return torch.from_numpy(nodes[start:stop].copy()), torch.from_numpy(side_arr[row].copy())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, help="Local GLM-5.3-Flash-BF16 directory (not needed for --dry-run)")
    parser.add_argument("--projector", type=Path, required=True)
    parser.add_argument("--projector-code", type=Path, default=DEFAULT_PROJECTOR_CODE)
    parser.add_argument("--sample-features", type=Path, required=True)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    projector, cfg = load_projector(args.projector, args.projector_code, device)
    states, side = load_sample_row(args.sample_features, args.row)

    if args.dry_run:
        out = project_fov(projector, states, side, device)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "states_shape": list(states.shape),
                    "side_shape": list(side.shape),
                    "projected_shape": list(out.shape),
                    "finite": bool(torch.isfinite(out).all()),
                }
            )
        )
        return

    if args.base_model is None:
        raise ValueError("--base-model is required when --dry-run is not set")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    )
    embed_layer = lm.get_input_embeddings()
    inputs_embeds = build_inputs_embeds(
        tokenizer, embed_layer, projector, cfg, states, side, embed_layer.weight.device
    )
    attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
    with torch.inference_mode():
        gen = lm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
        )
    print(tokenizer.decode(gen[0], skip_special_tokens=False))


if __name__ == "__main__":
    main()
