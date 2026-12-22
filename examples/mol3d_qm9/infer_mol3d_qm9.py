"""Standalone pure-PyTorch inference for 3D molecular HOMO-LUMO gap (Uni-Mol -> Projector -> GLM-5.3-Flash).

Requires only standard Python + PyTorch + NumPy + safetensors (+ transformers for vLLM/LLM generation).
Zero unicore, unimol_tools, or cluster-specific dependencies.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

# Built-in example: Ethanol (C2H6O, QM9 gdb_14, reference HOMO-LUMO gap = 9.2981 eV)
EXAMPLE_Z = np.array([6, 6, 8, 1, 1, 1, 1, 1, 1], dtype=np.int64)
EXAMPLE_POS = np.array(
    [
        [-0.0086, 1.5020, -0.0068],
        [0.0159, -0.0124, 0.0191],
        [1.3413, -0.5205, -0.0569],
        [-1.0369, 1.8744, -0.0079],
        [0.5065, 1.8772, 0.8819],
        [0.5078, 1.8758, -0.8962],
        [-0.5015, -0.3910, -0.8705],
        [-0.5018, -0.3900, 0.9091],
        [1.3357, -1.4835, -0.0422],
    ],
    dtype=np.float32,
)

PAD_ID, CLS_ID, SEP_ID, UNK_ID, VOCAB_SIZE = 0, 1, 2, 3, 31
Z_TO_TOKEN = {6: 4, 7: 5, 8: 6, 16: 7, 1: 8, 17: 9, 9: 10, 35: 11, 53: 12, 14: 13, 15: 14, 5: 15}
SYMBOL_TO_Z = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
MARKER = "\ufff0SAGE_PAYLOAD\ufff1"
QUESTION = (
    "Predict the HOMO-LUMO energy gap of this 3D organic molecule in eV "
    "(QM9 DFT B3LYP/6-31G(2df,p) convention). Reason briefly and return <answer>numeric_value</answer>."
)


class GaussianLayer(nn.Module):
    def __init__(self, k: int = 128, edge_types: int = VOCAB_SIZE * VOCAB_SIZE) -> None:
        super().__init__()
        self.k = k
        self.means = nn.Embedding(1, k)
        self.stds = nn.Embedding(1, k)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)

    def forward(self, dist: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        x = self.mul(edge_type).type_as(dist) * dist.unsqueeze(-1) + self.bias(edge_type).type_as(dist)
        x = x.expand(-1, -1, -1, self.k).float()
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return (torch.exp(-0.5 * ((x - mean) / std) ** 2) / (math.sqrt(2.0 * 3.14159) * std)).type_as(dist)


class NonLinearHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(in_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.gelu(self.linear1(x)))


class PairSelfAttention(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 64) -> None:
        super().__init__()
        self.embed_dim, self.num_heads, self.head_dim = embed_dim, num_heads, embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.in_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query: torch.Tensor, attn_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = query.shape
        q, k, v = self.in_proj(query).chunk(3, dim=-1)
        shape = (bsz, seq_len, self.num_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2).reshape(bsz * self.num_heads, seq_len, self.head_dim) * self.scaling
        k = k.view(shape).transpose(1, 2).reshape(bsz * self.num_heads, seq_len, self.head_dim)
        v = v.view(shape).transpose(1, 2).reshape(bsz * self.num_heads, seq_len, self.head_dim)
        attn_weights = torch.bmm(q, k.transpose(1, 2)) + attn_bias
        out = torch.bmm(torch.softmax(attn_weights.float(), dim=-1).type_as(attn_weights), v)
        out = out.view(bsz, self.num_heads, seq_len, self.head_dim).transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.out_proj(out), attn_weights


class PairTransformerLayer(nn.Module):
    def __init__(self, embed_dim: int = 512, ffn_dim: int = 2048, num_heads: int = 64) -> None:
        super().__init__()
        self.self_attn = PairSelfAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, attn_bias = self.self_attn(self.self_attn_layer_norm(x), attn_bias)
        x = x + h
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x)))), attn_bias


class TransformerEncoderWithPair(nn.Module):
    def __init__(self, layers: int = 15, embed_dim: int = 512, ffn_dim: int = 2048, heads: int = 64) -> None:
        super().__init__()
        self.emb_layer_norm = nn.LayerNorm(embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.final_head_layer_norm = nn.LayerNorm(heads)
        self.layers = nn.ModuleList([PairTransformerLayer(embed_dim, ffn_dim, heads) for _ in range(layers)])

    def forward(self, emb: torch.Tensor, attn_mask: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = emb.shape
        x = self.emb_layer_norm(emb) * (~padding_mask).unsqueeze(-1).type_as(emb)
        attn_bias = (
            attn_mask.view(bsz, -1, seq_len, seq_len)
            .masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
            .view(-1, seq_len, seq_len)
        )
        for layer in self.layers:
            x, attn_bias = layer(x, attn_bias)
        return self.final_layer_norm(x)


class UniMolEncoder(nn.Module):
    def __init__(self, layers: int = 15, embed_dim: int = 512, ffn_dim: int = 2048, heads: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=PAD_ID)
        self.gbf = GaussianLayer(128, VOCAB_SIZE * VOCAB_SIZE)
        self.gbf_proj = NonLinearHead(128, heads, 128)
        self.encoder = TransformerEncoderWithPair(layers=layers, embed_dim=embed_dim, ffn_dim=ffn_dim, heads=heads)

    def forward(self, tokens: torch.Tensor, dist: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        gbf = self.gbf_proj(self.gbf(dist, edge_type))
        bsz, seq_len, _, heads = gbf.shape
        attn_mask = gbf.permute(0, 3, 1, 2).contiguous().view(bsz * heads, seq_len, seq_len)
        return self.encoder(self.embed_tokens(tokens), attn_mask, tokens.eq(PAD_ID))


class ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ReadoutMLP(nn.Module):
    def __init__(self, in_dim: int = 512 * 6 + 6, hidden: int = 768) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU())
        self.blocks = nn.Sequential(ResBlock(hidden), ResBlock(hidden), ResBlock(hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.blocks(self.stem(x)))
        return out[:, 0], out[:, 1].clamp(-4.0, 2.0)


class AtomProjector(nn.Module):
    def __init__(self, spec: dict[str, Any], output_dim: int) -> None:
        super().__init__()
        self.atom_index = nn.Embedding(spec["max_atoms"], spec["index_dim"])
        width = spec["feature_dim"] + spec["index_dim"]
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, spec["hidden_dim"]),
            nn.GELU(),
            nn.Linear(spec["hidden_dim"], output_dim),
        )
        self.side = nn.Sequential(
            nn.Linear(spec["side_dim"], spec["side_hidden_dim"], bias=False),
            nn.GELU(),
            nn.Linear(spec["side_hidden_dim"], output_dim, bias=False),
        )

    def forward(self, values: torch.Tensor, atom_indices: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        h = torch.cat([values.float(), self.atom_index(atom_indices)], dim=-1)
        return self.layers(h) + self.side(side.float())


def load_xyz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = int(lines[0])
    z, pos = [], []
    for ln in lines[2 : 2 + n]:
        sym, x, y, zc = ln.split()[:4]
        z.append(SYMBOL_TO_Z[sym])
        pos.append([float(x), float(y), float(zc)])
    return np.asarray(z, dtype=np.int64), np.asarray(pos, dtype=np.float32)


def load_sample_row(sample_features: Path, row: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    nodes = np.load(sample_features / "nodes.npy")
    offsets = np.load(sample_features / "offsets.npy")
    side_arr = np.load(sample_features / "side.npy")
    start, stop = int(offsets[row]), int(offsets[row + 1])
    atoms = torch.from_numpy(nodes[start:stop].copy())
    side_row = torch.from_numpy(side_arr[row].copy())
    side = side_row.unsqueeze(0).expand(atoms.shape[0], -1) if side_row.ndim == 1 else side_row
    return atoms, side


@torch.inference_mode()
def encode_molecule(
    z: np.ndarray,
    pos: np.ndarray,
    unimol_ckpt: Path,
    readout_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    enc = UniMolEncoder()
    raw = torch.load(unimol_ckpt, map_location="cpu", weights_only=False)
    sd = raw.get("model", raw)
    enc.load_state_dict({k: v for k, v in sd.items() if k in enc.state_dict()}, strict=True)
    enc.eval()

    n = len(z)
    tok = torch.tensor([[CLS_ID, *(Z_TO_TOKEN.get(int(a), UNK_ID) for a in z), SEP_ID]], dtype=torch.long)
    coords = np.zeros((1, n + 2, 3), dtype=np.float32)
    coords[0, 1 : 1 + n] = pos - pos.mean(axis=0, keepdims=True)
    coord_t = torch.from_numpy(coords)
    rep = enc(tok, torch.cdist(coord_t, coord_t), tok.unsqueeze(2) * VOCAB_SIZE + tok.unsqueeze(1))[0]
    cls_raw, atoms_raw = rep[0].numpy(), rep[1 : 1 + n].numpy()

    report = json.loads((readout_dir / "readout_report.json").read_text(encoding="utf-8"))
    mean = np.asarray(report["standardization"]["mean"], dtype=np.float32)
    scale = np.asarray(report["standardization"]["scale"], dtype=np.float32)
    atoms_std = (atoms_raw - mean) / scale
    cls_std = (cls_raw - mean) / scale

    heavy, hetero = z > 1, (z == 7) | (z == 8) | (z == 9)
    heavy_m = atoms_std[heavy].mean(axis=0) if heavy.any() else atoms_std.mean(axis=0)
    hetero_m = atoms_std[hetero].mean(axis=0) if hetero.any() else np.zeros(512, dtype=np.float32)
    counts = np.array(
        [
            math.log1p(n),
            (z == 1).sum() / 29.0,
            (z == 6).sum() / 9.0,
            (z == 7).sum() / 9.0,
            (z == 8).sum() / 9.0,
            (z == 9).sum() / 9.0,
        ],
        dtype=np.float32,
    )
    desc = torch.from_numpy(
        np.concatenate(
            [cls_std, atoms_std.mean(axis=0), atoms_std.std(axis=0), atoms_std.max(axis=0), heavy_m, hetero_m, counts]
        )
    )[None, :]

    gap_mean, gap_std = float(report["gap_mean_ev"]), float(report["gap_std_ev"])
    mus, sigs = [], []
    for k in range(5):
        head = ReadoutMLP()
        head.load_state_dict(torch.load(readout_dir / f"readout_fold{k}.pt", map_location="cpu", weights_only=True))
        head.eval()
        mu_n, log_s = head(desc)
        mus.append(float(mu_n.item() * gap_std + gap_mean))
        sigs.append(float(math.exp(log_s.item()) * gap_std))
    mu = float(np.mean(mus))
    sig = float(math.sqrt(np.mean(np.square(sigs)) + np.var(mus)) * report["sigma_calibration_scale_val"])

    spec = report["side_spec"]
    centers = np.linspace(spec["rbf_min_ev"], spec["rbf_max_ev"], spec["rbf_bins"], dtype=np.float32)
    rbf = np.exp(-0.5 * ((mu - centers) / float(centers[1] - centers[0])) ** 2)
    rbf /= max(float(rbf.sum()), 1e-8)
    side_vec = np.concatenate([[(mu - gap_mean) / gap_std, math.log(max(sig, 1e-3))], rbf]).astype(np.float32)
    side_t = torch.from_numpy(np.repeat(side_vec[None, :], n, axis=0))
    return torch.from_numpy(atoms_std.astype(np.float16)), side_t, mu, sig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-features", type=Path, help="Precomputed sage-training-data-v1 features/ directory")
    parser.add_argument("--row", type=int, default=0, help="Row index inside --sample-features")
    parser.add_argument("--unimol-ckpt", type=Path, help="Uni-Mol checkpoint (mol_pre_all_h_220816.pt)")
    parser.add_argument("--readout-dir", type=Path, help="5-fold readout directory (encoders/mol3d/mol3d-qm9)")
    parser.add_argument("--projector-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--xyz", type=Path, help="Optional .xyz conformer; defaults to QM9 ethanol (gdb_14)")
    parser.add_argument("--api-base", help="OpenAI-compatible vLLM /v1 URL with --enable-prompt-embeds")
    parser.add_argument("--model", default="sage-sciperception")
    parser.add_argument("--dry-run-embeds", action="store_true")
    args = parser.parse_args(argv)

    result: dict[str, Any] = {}
    if args.sample_features is not None:
        atoms, side = load_sample_row(args.sample_features, args.row)
    else:
        if args.unimol_ckpt is None or args.readout_dir is None:
            raise ValueError("Pass either --sample-features or both --unimol-ckpt and --readout-dir")
        z, pos = load_xyz(args.xyz) if args.xyz else (EXAMPLE_Z, EXAMPLE_POS)
        atoms, side, mu, sig = encode_molecule(z, pos, args.unimol_ckpt, args.readout_dir)
        result["readout_gap_ev"] = round(mu, 4)
        result["readout_sigma_ev"] = round(sig, 4)

    n_atoms = int(atoms.shape[0])
    cfg = json.loads((args.projector_dir / "config.json").read_text(encoding="utf-8"))
    proj = AtomProjector(cfg["projector"], cfg["output_dim"])
    proj.load_state_dict(load_file(str(args.projector_dir / cfg["weights"])), strict=True)
    proj.eval()
    with torch.inference_mode():
        payload = proj(atoms, torch.arange(n_atoms, dtype=torch.long), side)

    result.update(
        {
            "n_atoms": n_atoms,
            "projected_shape": list(payload.shape),
            "projected_finite": bool(torch.isfinite(payload).all()),
            "projected_l2_norm_mean": round(float(payload.norm(dim=-1).mean()), 4),
        }
    )
    if args.dry_run_embeds or not args.api_base:
        print(json.dumps(result, indent=2))
        return

    from safetensors import safe_open
    from transformers import AutoTokenizer

    if args.base_model is None:
        raise ValueError("--base-model is required for vLLM prompt_embeds generation")
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    pspec = cfg["prompt"]
    body = f"{pspec['names'][0][0]}:\n{MARKER}\n\nQuestion: {QUESTION}"
    rendered = tok.apply_chat_template(
        [{"role": "system", "content": pspec["system"]}, {"role": "user", "content": body}],
        tokenize=False,
        add_generation_prompt=True,
        **pspec["template_kwargs"],
    )
    before, after = rendered.split(MARKER)
    ids_before = tok(before, add_special_tokens=False)["input_ids"]
    ids_after = tok(after, add_special_tokens=False)["input_ids"]
    ids = ids_before + [tok.pad_token_id or 0] * n_atoms + ids_after

    idx_map = json.loads((args.base_model / "model.safetensors.index.json").read_text())["weight_map"]
    embed_key = next(k for k in idx_map if k.endswith("embed_tokens.weight"))
    with safe_open(str(args.base_model / idx_map[embed_key]), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(embed_key)
        embeds = torch.cat([sl[t : t + 1] for t in ids], dim=0)
    embeds[len(ids_before) : len(ids_before) + n_atoms] = payload.to(embeds.dtype)

    buf = io.BytesIO()
    torch.save(embeds.contiguous(), buf)
    req_body = {
        "model": args.model,
        "temperature": 0.0,
        "max_tokens": 256,
        "prompt_embeds": base64.b64encode(buf.getvalue()).decode(),
        "skip_special_tokens": False,
    }
    req = Request(
        args.api_base.rstrip("/") + "/completions",
        data=json.dumps(req_body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=180) as resp:
        reply = json.load(resp)
    result["llm_response"] = reply["choices"][0]["text"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
