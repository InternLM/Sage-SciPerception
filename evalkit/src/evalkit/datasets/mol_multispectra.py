"""Multi-spectra molecular alignment, modality completion, de novo elucidation, and physics verifier."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from evalkit.datasets.base import EvalDataset, answer_span

SCORING_PROTOCOL = "mol-multispectra-v1"
MODALITIES = ("mol3d", "nmr_1h", "nmr_13c", "ir", "raman", "uv", "msms")
INVALID_STATUSES = frozenset({"truncated", "api_error", "empty", "missing"})
ATOMIC_MASS: dict[str, float] = {
    "H": 1.007825, "C": 12.0, "N": 14.003074, "O": 15.994915, "F": 18.998403,
    "P": 30.973762, "S": 31.972071, "Cl": 34.968853, "Br": 78.918337, "I": 126.904473,
}
ADDUCT_MASS: dict[str, float] = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823, "[M]+": -0.000549, "M": 0.0,
}
IR_BANDS: dict[str, tuple[float, float]] = {
    "oh_nh_stretch": (3200.0, 3650.0), "carbonyl": (1650.0, 1820.0),
    "triple_bond": (2100.0, 2260.0), "aromatic": (1450.0, 1620.0), "c_o_stretch": (1020.0, 1300.0),
}
_VALENCE = {"C": 4, "N": 3, "O": 2, "S": 2, "P": 3, "F": 1, "Cl": 1, "Br": 1, "I": 1, "B": 3}
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_SMILES_ATOM_RE = re.compile(r"Cl|Br|\[([A-Z][a-z]?)[^\]]*\]|([BCNOPSFIbcnops])")
_SMILES_ALLOWED_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/=#%\.$]+$")


@dataclass(frozen=True)
class MultiSpectraReference:
    eval_id: str
    tier: str
    track: str
    smiles: str
    inchikey14: str
    formula: str
    scaffold: str = ""
    modalities: tuple[str, ...] = ("nmr_1h", "nmr_13c")
    ablation_arm: str = "with_side"
    spectral_obs: dict[str, Any] = field(default_factory=dict)


def parse_formula(formula: str) -> dict[str, int]:
    """Parse a Hill-style molecular formula into element counts."""
    text, pos = formula.strip(), 0
    counts: dict[str, int] = {}
    for m in _FORMULA_RE.finditer(text):
        if m.start() != pos:
            return {}
        counts[m.group(1)] = counts.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
        pos = m.end()
    return counts if text and pos == len(text) else {}


def format_formula(counts: Mapping[str, int]) -> str:
    order = ([k for k in ("C", "H") if k in counts] if "C" in counts else []) + sorted(
        k for k in counts if k not in {"C", "H"}
    )
    return "".join(f"{el}{'' if counts[el] == 1 else counts[el]}" for el in order if counts[el] > 0)


def exact_mass_from_counts(counts: Mapping[str, int]) -> float | None:
    if not counts or not all(e in ATOMIC_MASS for e in counts):
        return None
    return sum(ATOMIC_MASS[el] * n for el, n in counts.items())


def dbe_from_counts(counts: Mapping[str, int]) -> float:
    x = sum(counts.get(hal, 0) for hal in ("F", "Cl", "Br", "I"))
    return counts.get("C", 0) - 0.5 * (counts.get("H", 0) + x) + 0.5 * (counts.get("N", 0) + counts.get("P", 0)) + 1.0


def _try_rdkit_analyze(smiles: str) -> dict[str, Any] | None:
    try:
        from rdkit import Chem, rdBase
        from rdkit.Chem import Descriptors, rdMolDescriptors
        from rdkit.Chem.inchi import MolToInchiKey
    except ImportError:
        return None
    with rdBase.BlockLogs():
        if not smiles.strip():
            return {"valid": False}
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) > 1:
            return {"valid": False}
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return {"valid": False}
        formula = rdMolDescriptors.CalcMolFormula(mol)
        smarts = {
            "hydroxyl": "[OX2H]", "amine": "[NX3;H2,H1;!$(NC=O)]", "carbonyl": "[CX3]=[OX1]",
            "triple_bond": "[CX2]#[CX2,NX1]", "aromatic": "a1aaaaa1",
            "c_o_stretch": "[#6][OX2][#6,#1]", "aldehyde": "[CX3H1](=O)[#6,#1]", "alkene": "[CX3]=[CX3]",
        }
        groups = {k for k, p in smarts.items() if (q := Chem.MolFromSmarts(p)) and mol.HasSubstructMatch(q)}
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        return {
            "valid": True, "canonical_smiles": Chem.MolToSmiles(mol, canonical=True),
            "inchikey14": MolToInchiKey(mol)[:14], "formula": formula,
            "counts": parse_formula(formula), "exact_mass": float(Descriptors.ExactMolWt(mol)),
            "groups": groups, "unique_c": len({ranks[a.GetIdx()] for a in mol.GetAtoms() if a.GetAtomicNum() == 6}),
        }


def _balanced_brackets(text: str) -> bool:
    depth = 0
    for ch in text:
        depth += 1 if ch == "(" else -1 if ch == ")" else 0
        if depth < 0:
            return False
    return depth == 0 and text.count("[") == text.count("]")


def _fallback_groups(text: str, heavy: Mapping[str, int]) -> set[str]:
    checks = {
        "carbonyl": "=O" in text or "O=" in text,
        "triple_bond": any(tok in text for tok in ("C#N", "N#C", "C#C")),
        "aromatic": "c1" in text.lower() and any(ch in text for ch in "cnos"),
        "c_o_stretch": "CO" in text or "OC" in text,
        "hydroxyl": ("CO" in text or "OC" in text) and (text.startswith("O") or text.endswith("O") or "(O)" in text),
        "alkene": "=C" in text,
    }
    groups = {name for name, hit in checks.items() if hit}
    if "aromatic" in groups:
        groups.discard("alkene")
    if "N" in heavy and "carbonyl" not in groups:
        groups.add("amine")
    return groups


def _fallback_analyze(smiles: str) -> dict[str, Any]:
    text = smiles.strip()
    if not text or "." in text or not _SMILES_ALLOWED_RE.match(text) or not _balanced_brackets(text):
        return {"valid": False}
    heavy: Counter[str] = Counter()
    for m in _SMILES_ATOM_RE.finditer(text):
        tok = m.group(1) or m.group(2) or m.group(0)
        heavy[tok.upper() if len(tok) == 1 else tok] += 1
    if not heavy:
        return {"valid": False}
    rings = sum(text.count(d) for d in "123456789") // 2
    arom = sum(1 for ch in text if ch in "cnops")
    bonds = max(sum(heavy.values()) - 1, 0) + rings + text.count("=") + 2 * text.count("#") + arom // 2
    est_h = max(0, sum(_VALENCE.get(el, 0) * n for el, n in heavy.items()) - 2 * bonds)
    counts = {**heavy, **({"H": est_h} if est_h else {})}
    return {
        "valid": True, "canonical_smiles": text,
        "inchikey14": hashlib.sha256(text.encode()).hexdigest()[:14].upper(),
        "formula": format_formula(counts), "counts": counts, "exact_mass": exact_mass_from_counts(counts),
        "groups": _fallback_groups(text, heavy), "unique_c": counts.get("C", 0),
    }


def _score_formula_and_mass(
    info: Mapping[str, Any], expected_formula: str, precursor_mz: float | None, adduct: str, mass_tol_da: float,
) -> tuple[float, float, list[str]]:
    counts, notes, f_score, m_score = info["counts"], [], 1.0, 1.0
    if expected_formula and (exp := parse_formula(expected_formula)) and counts != exp:
        els = set(counts) | set(exp)
        den = sum(max(counts.get(e, 0), exp.get(e, 0)) for e in els)
        f_score = 0.5 * sum(min(counts.get(e, 0), exp.get(e, 0)) for e in els) / den if den else 0.0
        notes.append(f"formula mismatch: {info['formula']} vs {expected_formula}")
    if precursor_mz is not None and info.get("exact_mass") is not None:
        pred_mz = float(info["exact_mass"]) + ADDUCT_MASS.get(adduct, 1.007276)
        delta = abs(pred_mz - float(precursor_mz))
        m_score = 1.0 if delta <= mass_tol_da else math.exp(-((delta - mass_tol_da) / max(mass_tol_da * 4, 0.05)))
        if delta > mass_tol_da:
            notes.append(f"precursor m/z mismatch: {pred_mz:.4f} vs {float(precursor_mz):.4f} (d={delta:.4f} Da)")
    return f_score, m_score, notes


def _score_nmr(
    info: Mapping[str, Any], nmr_1h: Sequence[float] | None, nmr_13c: Sequence[float] | None,
) -> tuple[float, list[str]]:
    checks, notes, groups = [], [], set(info.get("groups") or ())
    if nmr_13c:
        obs_c, uniq_c = [float(p) for p in nmr_13c], int(info.get("unique_c", 0))
        if uniq_c > 0:
            ratio = min(len(obs_c), uniq_c) / max(len(obs_c), uniq_c)
            checks.append(ratio)
            if ratio < 0.5:
                notes.append(f"13C peak count ({len(obs_c)}) mismatches unique C ({uniq_c})")
        co_ok = any(165.0 <= p <= 220.0 for p in obs_c) == ("carbonyl" in groups)
        checks.append(1.0 if co_ok else 0.0)
        if not co_ok:
            notes.append("13C carbonyl shift (165-220 ppm) disagrees with candidate")
        checks.append(1.0 if any(110.0 <= p <= 160.0 for p in obs_c) == bool(groups & {"aromatic", "alkene"}) else 0.25)
    if nmr_1h:
        obs_h = [float(p) for p in nmr_1h]
        checks.append(1.0 if any(6.4 <= p <= 8.8 for p in obs_h) == bool(groups & {"aromatic", "alkene"}) else 0.25)
        if any(9.2 <= p <= 10.6 for p in obs_h) and not (groups & {"aldehyde", "carbonyl"}):
            checks.append(0.0)
            notes.append("1H aldehyde shift (9.2-10.6 ppm) missing carbonyl")
        else:
            checks.append(1.0)
    return (sum(checks) / len(checks) if checks else 1.0), notes


def _score_ir(info: Mapping[str, Any], ir_peaks: Sequence[float] | None) -> tuple[float, list[str]]:
    if not ir_peaks:
        return 1.0, []
    obs = [float(p) for p in ir_peaks]
    obs_g = {k for k, (lo, hi) in IR_BANDS.items() if any(lo <= p <= hi for p in obs)}
    raw_g = set(info.get("groups") or ())
    cand_g = (raw_g & set(IR_BANDS)) | ({"oh_nh_stretch"} if raw_g & {"hydroxyl", "amine"} else set())
    if not (union := obs_g | cand_g):
        return 1.0, []
    notes = ([f"IR missing: {', '.join(sorted(obs_g - cand_g))}"] if obs_g - cand_g else []) + (
        [f"IR absent: {', '.join(sorted(cand_g - obs_g))}"] if cand_g - obs_g else []
    )
    return len(obs_g & cand_g) / len(union), notes


def verify_candidate_structure(
    smiles: str | None, *, expected_formula: str = "", precursor_mz: float | None = None,
    adduct: str = "[M+H]+", mass_tol_da: float = 0.02, nmr_1h_peaks: Sequence[float] | None = None,
    nmr_13c_peaks: Sequence[float] | None = None, ir_peaks: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Deterministic forward-physics verifier returning sub-scores, reward in [0, 1], and feedback."""
    text = (smiles or "").strip()
    rd = _try_rdkit_analyze(text) if text else None
    fb_info: dict[str, Any] = _fallback_analyze(text) if text else {"valid": False}
    backend, info = ("rdkit", rd) if rd is not None else ("fallback", fb_info)
    if not info.get("valid"):
        return {
            "backend": backend, "valid_smiles": False, "canonical_smiles": None, "inchikey14": None,
            "formula": None, "dbe": None, "dbe_valid": False, "formula_score": 0.0, "mass_score": 0.0,
            "nmr_score": 0.0, "ir_score": 0.0, "reward": 0.0,
            "violations": ["empty SMILES" if not text else "invalid or unsanitizable SMILES"],
            "feedback": "Candidate is not a valid single-fragment sanitized SMILES.",
        }
    dbe = dbe_from_counts(info["counts"])
    dbe_valid = dbe >= -0.01 and abs(dbe * 2 - round(dbe * 2)) < 1e-6
    f_score, m_score, fm_notes = _score_formula_and_mass(info, expected_formula, precursor_mz, adduct, mass_tol_da)
    nmr_score, nmr_notes = _score_nmr(info, nmr_1h_peaks, nmr_13c_peaks)
    ir_score, ir_notes = _score_ir(info, ir_peaks)
    violations = ([f"non-physical DBE={dbe:.2f}"] if not dbe_valid else []) + fm_notes + nmr_notes + ir_notes
    active = [
        (0.20, 1.0 if dbe_valid else 0.0),
        *([(0.25, f_score)] if expected_formula else []),
        *([(0.20, m_score)] if precursor_mz is not None else []),
        *([(0.20, nmr_score)] if (nmr_1h_peaks or nmr_13c_peaks) else []),
        *([(0.15, ir_score)] if ir_peaks else []),
    ]
    reward = sum(w * t for w, t in active) / sum(w for w, _ in active)
    fb = "All physics checks passed." if not violations else "Fix physics violations: " + "; ".join(violations) + "."
    return {
        "backend": backend, "valid_smiles": True, "canonical_smiles": info["canonical_smiles"],
        "inchikey14": info["inchikey14"], "formula": info["formula"], "dbe": round(dbe, 2),
        "dbe_valid": dbe_valid, "formula_score": round(f_score, 4), "mass_score": round(m_score, 4),
        "nmr_score": round(nmr_score, 4), "ir_score": round(ir_score, 4), "reward": round(float(reward), 4),
        "violations": violations, "feedback": fb,
    }


def _morgan_tanimoto(true_smiles: str, pred_smiles: str | None) -> float:
    if not pred_smiles:
        return 0.0
    try:
        from rdkit import Chem, DataStructs, rdBase
        from rdkit.Chem import AllChem
        with rdBase.BlockLogs():
            m1, m2 = Chem.MolFromSmiles(true_smiles), Chem.MolFromSmiles(pred_smiles)
            if m1 is None or m2 is None:
                return 0.0
            fp1 = AllChem.GetMorganFingerprintAsBitVect(m1, 2, nBits=2048)
            fp2 = AllChem.GetMorganFingerprintAsBitVect(m2, 2, nBits=2048)
            return float(DataStructs.TanimotoSimilarity(fp1, fp2))
    except ImportError:
        a = {true_smiles[i : i + 2] for i in range(max(len(true_smiles) - 1, 1))}
        b = {pred_smiles[i : i + 2] for i in range(max(len(pred_smiles) - 1, 1))}
        return len(a & b) / len(a | b) if (a | b) else 0.0


def score_retrieval_metrics(ranks: Sequence[int]) -> dict[str, Any]:
    n = len(ranks)
    if not n:
        return {"n": 0, "r@1": 0.0, "r@5": 0.0, "mrr": 0.0}
    return {
        "n": n, "r@1": sum(r == 1 for r in ranks) / n,
        "r@5": sum(1 <= r <= 5 for r in ranks) / n,
        "mrr": sum((1.0 / r if r > 0 else 0.0) for r in ranks) / n,
    }


def references_digest(references: Sequence[MultiSpectraReference]) -> str:
    payload = sorted(
        (r.eval_id, r.tier, r.track, r.inchikey14, r.smiles, list(r.modalities), r.ablation_arm) for r in references
    )
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


_TRACKS = frozenset({"track1_retrieval", "track1_completion", "track2_elucidation"})


def load_mol_multispectra(path: Path, *, expected_sha256: str | None = None) -> list[MultiSpectraReference]:
    refs, seen = [], set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        eid, tier = str(row.get("eval_id", "")).strip(), str(row.get("tier", "tier_a"))
        track, mods = str(row.get("track", "track2_elucidation")), tuple(str(m) for m in (row.get("modalities") or ()))
        if not eid or eid in seen or tier not in {"tier_a", "tier_b"} or track not in _TRACKS or not mods:
            raise ValueError(f"{path}:{lineno}: invalid tier/track/eval_id/modalities ({eid!r}, {tier!r}, {track!r})")
        seen.add(eid)
        refs.append(MultiSpectraReference(
            eid, tier, track, str(row.get("smiles", "")).strip(), str(row.get("inchikey14", "")).strip(),
            str(row.get("formula", "")).strip(), str(row.get("scaffold", "")).strip(), mods,
            str(row.get("ablation_arm", "with_side")), dict(row.get("spectral_obs") or {}),
        ))
    if not refs:
        raise ValueError(f"{path}: empty multi-spectra reference file")
    if expected_sha256 is not None and (digest := references_digest(refs)) != expected_sha256:
        raise ValueError(f"{path}: digest {digest} != expected {expected_sha256}")
    return refs


def _agg_eluc(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    keys = ("inchikey14_acc@1", "acc@1", "tanimoto_morgan", "valid_rate", "formula_valid", "verifier_reward")
    if not n:
        return {"n": 0, **dict.fromkeys(keys, 0.0)}
    fields = ("inchikey14_match", "exact_smiles", "tanimoto_morgan", "valid_smiles", "formula_exact", "verifier_reward")
    return {"n": n, **{k: sum(r[f] for r in rows) / n for k, f in zip(keys, fields, strict=True)}}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na > 0 and nb > 0 else 0.0


def _score_one_item(ref: MultiSpectraReference, status: str, span: str) -> dict[str, Any]:
    if ref.track == "track1_retrieval":
        try:
            parsed = json.loads(span) if span else []
            ranked = [str(x) for x in parsed] if isinstance(parsed, list) else []
        except ValueError:
            ranked = [tok.strip() for tok in span.split(",") if tok.strip()]
        target = str(ref.spectral_obs.get("target_id") or ref.inchikey14)
        return {"eval_id": ref.eval_id, "tier": ref.tier, "track": ref.track, "status": status,
                "rank": ranked.index(target) + 1 if target in ranked else 0}
    if ref.track == "track1_completion":
        cos, target_vec = 0.0, ref.spectral_obs.get("target_vector") or []
        try:
            pred = json.loads(span) if span and target_vec else None
            cos = _cosine([float(x) for x in pred], [float(x) for x in target_vec]) if isinstance(pred, list) else 0.0
        except (ValueError, TypeError):
            cos = 0.0
        return {"eval_id": ref.eval_id, "tier": ref.tier, "track": ref.track, "status": status, "cosine": cos}
    obs = ref.spectral_obs
    ver = verify_candidate_structure(
        span, expected_formula=ref.formula, precursor_mz=obs.get("precursor_mz"),
        adduct=str(obs.get("adduct", "[M+H]+")), nmr_1h_peaks=obs.get("nmr_1h_peaks"),
        nmr_13c_peaks=obs.get("nmr_13c_peaks"), ir_peaks=obs.get("ir_peaks"),
    )
    tan = round(_morgan_tanimoto(ref.smiles, ver["canonical_smiles"]), 4) if ver["valid_smiles"] else 0.0
    return {
        "eval_id": ref.eval_id, "tier": ref.tier, "track": ref.track, "modalities": list(ref.modalities),
        "num_modalities": len(ref.modalities), "ablation_arm": ref.ablation_arm, "status": status,
        "predicted_smiles": ver["canonical_smiles"], "valid_smiles": ver["valid_smiles"],
        "inchikey14_match": bool(ver["valid_smiles"] and ver["inchikey14"] == ref.inchikey14),
        "exact_smiles": bool(ver["valid_smiles"] and ver["canonical_smiles"] == ref.smiles),
        "formula_exact": bool(ver["valid_smiles"] and (not ref.formula or ver["formula"] == ref.formula)),
        "tanimoto_morgan": tan, "verifier_reward": ver["reward"],
    }


def _marginal_and_ablation(
    by_count: Mapping[str, Mapping[str, Any]], by_arm: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, float]]:
    gain: dict[str, float] = {}
    for a, b, tag in (("1", "2", "1_to_2"), ("2", "3+", "2_to_3plus"), ("1", "3+", "1_to_3plus")):
        if a in by_count and b in by_count:
            gain[f"gain_{tag}_ik14"] = round(by_count[b]["inchikey14_acc@1"] - by_count[a]["inchikey14_acc@1"], 4)
            gain[f"gain_{tag}_tanimoto"] = round(by_count[b]["tanimoto_morgan"] - by_count[a]["tanimoto_morgan"], 4)
    delta: dict[str, float] = {}
    if "with_side" in by_arm and "no_side" in by_arm:
        w, n = by_arm["with_side"], by_arm["no_side"]
        delta["with_minus_no_side_ik14"] = round(w["inchikey14_acc@1"] - n["inchikey14_acc@1"], 4)
        delta["with_minus_no_side_tanimoto"] = round(w["tanimoto_morgan"] - n["tanimoto_morgan"], 4)
    return gain, delta


class MolMultiSpectra(EvalDataset[MultiSpectraReference]):
    name = "mol-multispectra"
    protocol = SCORING_PROTOCOL

    def load(self, references: Path) -> list[MultiSpectraReference]:
        return load_mol_multispectra(references)

    def metadata(self, references: Sequence[MultiSpectraReference]) -> dict[str, Any]:
        return {
            "references_sha256": references_digest(references), "reference_rows": len(references),
            "tiers": sorted({ref.tier for ref in references}), "tracks": sorted({ref.track for ref in references}),
            "ablation_arms": sorted({ref.ablation_arm for ref in references}), "primary_metric": "inchikey14_acc@1",
        }

    def score_items(
        self, references: Sequence[MultiSpectraReference], predictions: Mapping[str, Mapping[str, Any]], *,
        workers: int = 1,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rows, statuses, eluc_rows, ret_ranks, comp_cos = [], Counter[str](), [], [], []
        by_tier, by_cnt, by_set, by_arm = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for ref in references:
            rec = predictions.get(ref.eval_id)
            status = str(rec.get("status", "ok")) if rec is not None else "missing"
            statuses[status] += 1
            raw = "" if rec is None or status in INVALID_STATUSES else str(rec.get("content") or "")
            row = _score_one_item(ref, status, answer_span(raw))
            rows.append(row)
            if ref.track == "track1_retrieval":
                ret_ranks.append(int(row["rank"]))
            elif ref.track == "track1_completion":
                comp_cos.append(float(row["cosine"]))
            else:
                eluc_rows.append(row)
                by_tier[ref.tier].append(row)
                by_cnt["3+" if len(ref.modalities) >= 3 else str(len(ref.modalities))].append(row)
                by_set["+".join(sorted(ref.modalities))].append(row)
                by_arm[ref.ablation_arm].append(row)
        eluc = _agg_eluc(eluc_rows)
        cnt_m = {k: _agg_eluc(v) for k, v in sorted(by_cnt.items())}
        arm_m = {k: _agg_eluc(v) for k, v in sorted(by_arm.items())}
        gain, abl_delta = _marginal_and_ablation(cnt_m, arm_m)
        ret = score_retrieval_metrics(ret_ranks)
        comp = {"n": len(comp_cos), "mean_cosine": sum(comp_cos) / len(comp_cos) if comp_cos else 0.0}
        return {
            "metric": "InChIKey14@1" if eluc_rows else "R@1",
            "score": eluc["inchikey14_acc@1"] if eluc_rows else ret["r@1"],
            **eluc, "track1_retrieval": ret, "track1_completion": comp,
            "by_tier": {k: _agg_eluc(v) for k, v in sorted(by_tier.items())},
            "by_modality_count": cnt_m, "by_modality_set": {k: _agg_eluc(v) for k, v in sorted(by_set.items())},
            "marginal_gain": gain, "by_ablation_arm": arm_m, "ablation_delta": abl_delta,
            "statuses": dict(sorted(statuses.items())), "missing": statuses["missing"],
        }, rows
