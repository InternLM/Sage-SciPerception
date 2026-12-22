"""Standalone pure-PyTorch inference for the Alberts 1H/13C NMR scientific projector (`nmr-elucidation`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
import torch

DEFAULT_PROJECTOR_CODE = Path(__file__).resolve().parents[2] / "modeling_projector.py"


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normalize_1d(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32).reshape(-1)
    mx = float(np.max(np.abs(x)))
    return x / mx if mx > 0 else np.zeros_like(x)


def load_sample_row(sample_features: Path, row: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nodes = np.load(sample_features / "nodes.npy")
    offsets = np.load(sample_features / "offsets.npy")
    modality = np.load(sample_features / "modality.npy")
    side_arr = np.load(sample_features / "side.npy")
    start, stop = int(offsets[row]), int(offsets[row + 1])
    states = torch.from_numpy(nodes[start:stop].copy()).float()
    discrete = torch.from_numpy(modality[start:stop].copy()).long()
    side_row = torch.from_numpy(side_arr[row].copy()).float()
    side = side_row.unsqueeze(0).expand(states.shape[0], -1) if side_row.ndim == 1 else side_row
    return states, discrete, side


@torch.inference_mode()
def project_features(
    states: torch.Tensor,
    discrete: torch.Tensor,
    side: torch.Tensor,
    projector_dir: Path,
    projector_code: Path = DEFAULT_PROJECTOR_CODE,
    device: str = "cpu",
) -> dict[str, Any]:
    proj_mod = load_module(projector_code, "modeling_projector")
    cfg = json.loads((projector_dir / "config.json").read_text(encoding="utf-8"))
    projector = proj_mod.build(cfg["projector"], cfg["output_dim"]).to(device).eval()
    projector.load_state_dict(load_file(str(projector_dir / cfg["weights"])), strict=True)
    n_tok = int(states.shape[0])
    atom_indices = torch.arange(n_tok, dtype=torch.long, device=device)
    projected = projector(
        states.float().to(device), atom_indices, discrete.long().to(device), side=side.float().to(device)
    )
    return {
        "projected_shape": list(projected.shape),
        "projected_l2_mean": float(projected.norm(dim=-1).mean()),
        "finite": bool(torch.isfinite(projected).all()),
        "side_prob_mean": float(side.mean()),
        "side_prob_max": float(side.max()),
    }


@torch.inference_mode()
def project_nmr(
    hnmr: np.ndarray,
    cnmr: np.ndarray,
    encoder_ckpt: Path,
    encoder_code: Path,
    projector_dir: Path,
    projector_code: Path = DEFAULT_PROJECTOR_CODE,
    features_json: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    enc_mod = load_module(encoder_code, "nmr_encoder_mod")
    ckpt = torch.load(encoder_ckpt, map_location="cpu", weights_only=False)
    d_model = int(ckpt["feature_dim"])
    encoder = enc_mod.NmrSpectrumEncoder(d_model=d_model).to(device).eval()
    encoder.load_state_dict(ckpt["encoder"], strict=True)
    pool_attn = torch.nn.Linear(d_model, 1).to(device).eval()
    pool_attn.load_state_dict(ckpt["pool_attn"], strict=True)
    side_head = torch.nn.Sequential(
        torch.nn.LayerNorm(d_model * 2),
        torch.nn.Linear(d_model * 2, d_model),
        torch.nn.GELU(),
        torch.nn.Dropout(0.0),
        torch.nn.Linear(d_model, int(ckpt["side_dim"])),
    ).to(device).eval()
    side_head.load_state_dict(ckpt["side_head"], strict=True)

    h = torch.from_numpy(normalize_1d(hnmr))[None, None, :].to(device)
    c = torch.from_numpy(normalize_1d(cnmr))[None, None, :].to(device)
    mem = encoder(h, c)
    w = torch.softmax(pool_attn(mem), dim=1)
    pooled = torch.cat([mem.mean(dim=1), (mem * w).sum(dim=1)], dim=-1)
    side_prob = torch.sigmoid(side_head(pooled) / float(ckpt["temperature"]))

    fjson = features_json or (encoder_ckpt.parent / "features.json")
    stats = json.loads(fjson.read_text(encoding="utf-8"))["standardization"]
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device)
    scale = torch.tensor(stats["scale"], dtype=torch.float32, device=device)
    states = ((mem[0].float() - mean) / scale).to(torch.float16).float()
    n_tok = int(states.shape[0])
    discrete = torch.cat([torch.zeros(n_tok // 2, dtype=torch.long), torch.ones(n_tok // 2, dtype=torch.long)])[:, None]
    return project_features(states, discrete, side_prob.repeat(n_tok, 1), projector_dir, projector_code, device)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-features", type=Path, help="Precomputed sage-training-data-v1 features/ directory")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--spectra-npz", type=Path, help="NPZ with raw hnmr [N, 10000] and cnmr [N, 10000] arrays")
    parser.add_argument("--encoder-ckpt", type=Path)
    parser.add_argument("--encoder-code", type=Path)
    parser.add_argument("--features-json", type=Path)
    parser.add_argument("--projector-dir", type=Path, required=True)
    parser.add_argument("--projector-code", type=Path, default=DEFAULT_PROJECTOR_CODE)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if args.sample_features is not None:
        states, discrete, side = load_sample_row(args.sample_features, args.row)
        res = project_features(states, discrete, side, args.projector_dir, args.projector_code, args.device)
    else:
        if args.spectra_npz is None or args.encoder_ckpt is None or args.encoder_code is None:
            raise ValueError("Pass either --sample-features or --spectra-npz + --encoder-ckpt + --encoder-code")
        pack = np.load(args.spectra_npz)
        res = project_nmr(
            pack["hnmr"][args.row],
            pack["cnmr"][args.row],
            args.encoder_ckpt,
            args.encoder_code,
            args.projector_dir,
            args.projector_code,
            args.features_json,
            args.device,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
