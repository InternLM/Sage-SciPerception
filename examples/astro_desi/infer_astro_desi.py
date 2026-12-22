"""Standalone pure-PyTorch inference example for DESI optical spectra -> GLM-5.3-Flash projector."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import pickle
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from safetensors.torch import load_file
import torch
from torch import Tensor, nn
from torch.nn import functional as F

POOL_TOKENS = 64
NUM_BINS = 64
QUESTION = (
    "Estimate the spectroscopic redshift (z) of this DESI extragalactic source from its optical spectrum "
    "and scientific readout. Reason briefly and return <answer>numeric_value</answer>."
)
DEFAULT_PROJECTOR_CODE = Path(__file__).resolve().parents[2] / "modeling_projector.py"


class LayerNorm(nn.Module):
    def __init__(self, shape: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.normalized_shape = (shape,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        self.encoder = nn.Linear(in_features, hidden_features, bias=bias)
        self.decoder = nn.Linear(hidden_features, in_features, bias=bias)
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: Tensor) -> Tensor:
        x = self.decoder(F.gelu(self.encoder(x)))
        return self.dropout_layer(x) if self.dropout_layer is not None else x


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        self.embedding_dim, self.num_heads, self.dropout = embedding_dim, num_heads, dropout
        self.attention = nn.Linear(embedding_dim, 3 * embedding_dim, bias=bias)
        self.projection = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.attention(x).split(self.embedding_dim, dim=2)
        hd = dim // self.num_heads
        q, k, v = (t.view(bsz, seq_len, self.num_heads, hd).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return self.residual_dropout(self.projection(y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)))


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        self.layernorm1 = LayerNorm(embedding_dim, bias=bias)
        self.attention = SelfAttention(embedding_dim, num_heads, dropout=dropout, bias=bias)
        self.layernorm2 = LayerNorm(embedding_dim, bias=bias)
        self.mlp = MLP(embedding_dim, 4 * embedding_dim, dropout=dropout, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.layernorm1(x))
        return x + self.mlp(self.layernorm2(x))


class SpecFormer(nn.Module):
    def __init__(
        self,
        input_dim: int = 22,
        embed_dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 6,
        max_len: int = 800,
        slice_section_length: int = 20,
        slice_overlap: int = 10,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.slice_section_length, self.slice_overlap = slice_section_length, slice_overlap
        self.data_embed = nn.Linear(input_dim, embed_dim)
        self.position_embed = nn.Embedding(max_len, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_layernorm = LayerNorm(embed_dim, bias=True)
        self.head = nn.Linear(embed_dim, input_dim, bias=True)

    def encode_tokens(self, flux: Tensor, pool_tokens: int = POOL_TOKENS) -> Tensor:
        x = (flux.unsqueeze(-1) if flux.ndim == 2 else flux).float()
        std = x.std(dim=1, keepdim=True).clamp(min=0.2)
        mean = x.mean(dim=1, keepdim=True)
        normed = (x - mean) / std
        step = self.slice_section_length - self.slice_overlap
        n_full = (normed.shape[1] - self.slice_section_length) // step + 1
        slices = normed.squeeze(-1).unfold(1, self.slice_section_length, step)[:, :n_full, :]
        padded = F.pad(slices, (2, 0, 1, 0), value=0.0)
        padded[:, 0, 0] = (mean.reshape(-1) - 2.0) / 2.0
        padded[:, 0, 1] = (std.reshape(-1) - 2.0) / 8.0
        pos = torch.arange(padded.shape[1], device=padded.device)
        h = self.data_embed(padded) + self.position_embed(pos)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_layernorm(h)
        bins = F.adaptive_avg_pool1d(h[:, 1:, :].transpose(1, 2), pool_tokens - 1).transpose(1, 2)
        return torch.cat([h[:, :1, :], bins], dim=1)


class SpectralRedshiftReadout(nn.Module):
    def __init__(self, in_dim: int = 768, hidden_dim: int = 384, n_tokens: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, n_tokens, hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=6,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.queries = nn.Parameter(torch.randn(1, 4, hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=6, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 6),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 6, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
        )
        self.bin_head = nn.Linear(256, NUM_BINS)
        self.delta_head = nn.Linear(256, 1)
        self.log_sigma_head = nn.Linear(256, 1)
        self.register_buffer("bin_centers", torch.linspace(0.0, 2.0, NUM_BINS))

    def forward(self, x: Tensor, temperature: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
        h = self.encoder(self.proj(x) + self.pos)
        pooled, _ = self.attn(self.queries.expand(h.size(0), -1, -1), h, h, need_weights=False)
        feat = torch.cat([h[:, 0, :], h.mean(dim=1), pooled.reshape(h.size(0), -1)], dim=-1)
        zf = self.mlp(feat)
        probs = F.softmax(self.bin_head(zf) / temperature, dim=-1)
        z_hat = ((probs * self.bin_centers).sum(dim=-1) + self.delta_head(zf).squeeze(-1)).clamp(0.0, 2.5)
        sigma = F.softplus(self.log_sigma_head(zf).squeeze(-1)) + 1e-3
        return z_hat, probs, sigma


class _Stub:
    def __init__(self, *a: Any, **kw: Any) -> None:
        pass

    def __setstate__(self, s: Any) -> None:
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod: str, name: str) -> Any:
        if mod.startswith(("lightning", "pytorch_lightning", "astroclip")):
            return dict if "Dict" in name else _Stub
        return super().find_class(mod, name)


class _SafePickle:
    Unpickler = _Unpickler
    load = staticmethod(lambda f, **kw: _Unpickler(f, **kw).load())
    UnpicklingError = pickle.UnpicklingError


def load_projector(
    projector_dir: Path,
    projector_code: Path = DEFAULT_PROJECTOR_CODE,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    cfg = json.loads((projector_dir / "config.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("modeling_projector", projector_code)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load projector module from {projector_code}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    proj = mod.build(cfg["projector"], cfg["output_dim"])
    proj.load_state_dict(load_file(str(projector_dir / cfg["weights"]), device="cpu"), strict=True)
    return proj.to(torch.device(device)).requires_grad_(False).eval(), cfg


def load_sample_row(sample_features: Path, row: int = 0) -> tuple[Tensor, Tensor]:
    nodes = np.load(sample_features / "nodes.npy")
    offsets = np.load(sample_features / "offsets.npy")
    side_arr = np.load(sample_features / "side.npy")
    start, stop = int(offsets[row]), int(offsets[row + 1])
    return torch.from_numpy(nodes[start:stop].copy()), torch.from_numpy(side_arr[row].copy())


def project_spectrum(proj: nn.Module, tokens: Tensor, side: Tensor, device: torch.device | str = "cpu") -> Tensor:
    dev = torch.device(device)
    n_tokens = int(tokens.shape[0])
    side_rep = side.unsqueeze(0).expand(n_tokens, -1) if side.ndim == 1 else side
    positions = torch.arange(n_tokens, dtype=torch.long, device=dev)
    with torch.inference_mode():
        return proj(tokens.float().to(dev), positions, side=side_rep.float().to(dev))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-features", type=Path, help="Precomputed sage-training-data-v1 features/ directory")
    parser.add_argument("--row", type=int, default=0, help="Row index inside --sample-features")
    parser.add_argument("--flux-npy", type=Path, help="1D [7781] or 2D [1, 7781] DESI optical flux array")
    parser.add_argument("--specformer-ckpt", type=Path, help="polymathic-ai/specformer checkpoint (.ckpt)")
    parser.add_argument("--readout-pt", type=Path, help="Calibrated SpectralRedshiftReadout weights (readout.pt)")
    parser.add_argument("--projector-dir", required=True, type=Path)
    parser.add_argument("--projector-code", type=Path, default=DEFAULT_PROJECTOR_CODE)
    parser.add_argument("--api-base", help="Optional vLLM OpenAI base URL (e.g. http://127.0.0.1:8000/v1)")
    parser.add_argument(
        "--base-model", type=Path, help="GLM-5.3-Flash-BF16 directory (required when --api-base is set)"
    )
    parser.add_argument("--model", default="sage-sciperception")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    proj, _ = load_projector(args.projector_dir, args.projector_code, device)

    result: dict[str, Any] = {}
    if args.sample_features is not None:
        tokens, side_obj = load_sample_row(args.sample_features, args.row)
        tokens = tokens.to(device)
        side_obj = side_obj.to(device)
    else:
        if args.flux_npy is None or args.specformer_ckpt is None or args.readout_pt is None:
            raise ValueError("Pass either --sample-features or all of --flux-npy, --specformer-ckpt, --readout-pt")
        flux = np.load(args.flux_npy).astype(np.float32)
        if flux.ndim == 1:
            flux = flux[None, :]
        sf_ckpt = torch.load(args.specformer_ckpt, map_location="cpu", weights_only=False, pickle_module=_SafePickle)
        hp = dict(sf_ckpt.get("hyper_parameters", {}))
        sf = SpecFormer(
            **{
                k: int(hp[k])
                for k in (
                    "input_dim",
                    "embed_dim",
                    "num_layers",
                    "num_heads",
                    "max_len",
                    "slice_section_length",
                    "slice_overlap",
                )
                if k in hp
            }
        )
        sf.load_state_dict(sf_ckpt["state_dict"], strict=True)
        sf.to(device).eval()

        ro_ckpt = torch.load(args.readout_pt, map_location="cpu", weights_only=False)
        ro = SpectralRedshiftReadout()
        ro.load_state_dict(ro_ckpt["state_dict"], strict=True)
        ro.to(device).eval()

        mean = torch.as_tensor(ro_ckpt["token_mean"], dtype=torch.float32, device=device)
        scale = torch.as_tensor(ro_ckpt["token_scale"], dtype=torch.float32, device=device)
        temp = float(ro_ckpt["temperature"])
        z_mean, z_std = float(ro_ckpt["z_mean"]), float(ro_ckpt["z_std"])

        with torch.inference_mode():
            raw_tokens = sf.encode_tokens(torch.from_numpy(flux).to(device), pool_tokens=POOL_TOKENS)
            std_tokens = (raw_tokens - mean) / scale
            z_hat, probs, sigma = ro(std_tokens, temperature=temp)
            side_batch = torch.cat(
                [
                    ((z_hat - z_mean) / max(z_std, 1e-6))[:, None],
                    z_hat[:, None],
                    sigma[:, None],
                    (1.0 / (1.0 + z_hat.clamp(min=0.0)))[:, None],
                    probs,
                ],
                dim=1,
            )
            tokens = std_tokens[0]
            side_obj = side_batch[0]
            result["readout_z"] = float(z_hat[0].item())
            result["readout_sigma"] = float(sigma[0].item())

    projected = project_spectrum(proj, tokens, side_obj, device)
    side_rep = side_obj.unsqueeze(0).expand(int(tokens.shape[0]), -1) if side_obj.ndim == 1 else side_obj
    result.update(
        {
            "tokens_shape": list(tokens.shape),
            "side_shape": list(side_rep.shape),
            "projected_shape": list(projected.shape),
            "projected_finite": bool(torch.isfinite(projected).all()),
            "projected_norm": float(projected.norm().item()),
        }
    )

    if args.api_base:
        if args.base_model is None:
            raise ValueError("--base-model is required when --api-base is set")
        from evalkit.glm_prompt_embeds import GlmProjectorSession

        session = GlmProjectorSession(args.base_model, args.projector_dir, args.projector_code)
        body = session.body(
            tokens.cpu(),
            question=QUESTION,
            side=side_rep.cpu(),
            model=args.model,
            temperature=0.0,
            max_tokens=256,
        )
        req = Request(
            args.api_base.rstrip("/") + "/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with build_opener(ProxyHandler({})).open(req, timeout=180) as resp:
            payload = json.load(resp)
        result["llm_response"] = payload["choices"][0]["text"]

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
