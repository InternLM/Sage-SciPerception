"""Offline CPU unit tests for the multi-spectra molecular EvalKit protocol and physics verifier."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from evalkit.cli import main
from evalkit.datasets import DATASETS
from evalkit.datasets.mol_multispectra import (
    MolMultiSpectra,
    MultiSpectraReference,
    dbe_from_counts,
    exact_mass_from_counts,
    load_mol_multispectra,
    parse_formula,
    references_digest,
    score_retrieval_metrics,
    verify_candidate_structure,
)


def _write_refs(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_registration_and_lazy_imports() -> None:
    ds = DATASETS["mol-multispectra"]
    assert isinstance(ds, MolMultiSpectra)
    assert ds.protocol == "mol-multispectra-v1"
    code = (
        "import sys; from evalkit.datasets import DATASETS; "
        "assert 'mol-multispectra' in DATASETS; "
        "assert not {'rdkit', 'torch', 'h5py', 'scipy', 'myopic_mces', 'pulp'}.intersection(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_formula_mass_dbe_and_verifier_physics() -> None:
    counts = parse_formula("C2H6O")
    assert counts == {"C": 2, "H": 6, "O": 1}
    assert exact_mass_from_counts(counts) == pytest.approx(46.041865, abs=1e-4)
    assert dbe_from_counts(counts) == pytest.approx(0.0)
    assert dbe_from_counts(parse_formula("C6H6")) == pytest.approx(4.0)

    good = verify_candidate_structure(
        "CCO",
        expected_formula="C2H6O",
        precursor_mz=47.0491,
        adduct="[M+H]+",
        nmr_1h_peaks=[1.18, 3.65],
        nmr_13c_peaks=[18.2, 58.1],
        ir_peaks=[3350.0, 1050.0],
    )
    assert good["valid_smiles"] is True
    assert good["dbe_valid"] is True
    assert good["formula_score"] == pytest.approx(1.0)
    assert good["mass_score"] == pytest.approx(1.0)
    assert good["nmr_score"] >= 0.8
    assert good["ir_score"] >= 0.8
    assert good["reward"] >= 0.9

    bad_formula = verify_candidate_structure(
        "c1ccccc1",
        expected_formula="C2H6O",
        precursor_mz=47.0491,
        nmr_13c_peaks=[18.2, 58.1],
        ir_peaks=[3350.0, 1050.0],
    )
    assert bad_formula["valid_smiles"] is True
    assert bad_formula["reward"] < good["reward"]
    assert bad_formula["violations"]

    invalid = verify_candidate_structure("not(a[smiles")
    assert invalid["valid_smiles"] is False
    assert invalid["reward"] == 0.0
    assert invalid["violations"]

    empty = verify_candidate_structure("")
    assert empty["valid_smiles"] is False and empty["reward"] == 0.0


def test_track1_retrieval_completion_and_track2_marginal_gain_and_ablation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ik_etoh = verify_candidate_structure("CCO")["inchikey14"]
    ik_ace = verify_candidate_structure("CC(=O)C")["inchikey14"]
    ik_ben = verify_candidate_structure("c1ccccc1")["inchikey14"]
    assert ik_etoh and ik_ace and ik_ben

    refs = [
        {
            "eval_id": "ms:ret:1", "tier": "tier_a", "track": "track1_retrieval",
            "smiles": "CCO", "inchikey14": ik_etoh, "formula": "C2H6O",
            "modalities": ["mol3d", "ir", "nmr_1h"],
            "spectral_obs": {"target_id": ik_etoh},
        },
        {
            "eval_id": "ms:ret:2", "tier": "tier_b", "track": "track1_retrieval",
            "smiles": "c1ccccc1", "inchikey14": ik_ben, "formula": "C6H6",
            "modalities": ["msms", "nmr_13c"],
            "spectral_obs": {"target_id": ik_ben},
        },
        {
            "eval_id": "ms:cmp:1", "tier": "tier_a", "track": "track1_completion",
            "smiles": "CCO", "inchikey14": ik_etoh, "formula": "C2H6O",
            "modalities": ["mol3d", "ir"],
            "spectral_obs": {"target_vector": [1.0, 0.0, 0.5]},
        },
        # Track 2: 1 spectrum (miss) vs 2 spectra (hit) vs 3+ spectra (hit) + no_side ablation
        {
            "eval_id": "ms:eluc:1m:with", "tier": "tier_b", "track": "track2_elucidation",
            "smiles": "CC(=O)C", "inchikey14": ik_ace, "formula": "C3H6O",
            "modalities": ["msms"], "ablation_arm": "with_side",
            "spectral_obs": {"precursor_mz": 59.0491, "adduct": "[M+H]+"},
        },
        {
            "eval_id": "ms:eluc:2m:with", "tier": "tier_a", "track": "track2_elucidation",
            "smiles": "CCO", "inchikey14": ik_etoh, "formula": "C2H6O",
            "modalities": ["msms", "nmr_13c"], "ablation_arm": "with_side",
            "spectral_obs": {"precursor_mz": 47.0491, "nmr_13c_peaks": [18.2, 58.1]},
        },
        {
            "eval_id": "ms:eluc:3m:with", "tier": "tier_a", "track": "track2_elucidation",
            "smiles": "c1ccccc1", "inchikey14": ik_ben, "formula": "C6H6",
            "modalities": ["msms", "nmr_13c", "ir"], "ablation_arm": "with_side",
            "spectral_obs": {"precursor_mz": 79.0542, "nmr_13c_peaks": [128.5], "ir_peaks": [1480.0]},
        },
        {
            "eval_id": "ms:eluc:3m:noside", "tier": "tier_a", "track": "track2_elucidation",
            "smiles": "c1ccccc1", "inchikey14": ik_ben, "formula": "C6H6",
            "modalities": ["msms", "nmr_13c", "ir"], "ablation_arm": "no_side",
            "spectral_obs": {"precursor_mz": 79.0542, "nmr_13c_peaks": [128.5], "ir_peaks": [1480.0]},
        },
    ]
    ref_path = tmp_path / "refs.jsonl"
    _write_refs(ref_path, refs)
    loaded = load_mol_multispectra(ref_path)
    assert len(loaded) == 7
    digest = references_digest(loaded)
    assert load_mol_multispectra(ref_path, expected_sha256=digest) == loaded
    with pytest.raises(ValueError, match="digest"):
        load_mol_multispectra(ref_path, expected_sha256="0" * 64)

    preds = [
        {"eval_id": "ms:ret:1", "status": "ok", "content": f"<answer>{json.dumps([ik_etoh, ik_ben])}</answer>"},
        {"eval_id": "ms:ret:2", "status": "ok", "content": f"<answer>{json.dumps([ik_ace, ik_etoh, ik_ben])}</answer>"},
        {"eval_id": "ms:cmp:1", "status": "ok", "content": "<answer>[1.0, 0.0, 0.5]</answer>"},
        {"eval_id": "ms:eluc:1m:with", "status": "ok", "content": "<answer>CCC</answer>"},
        {"eval_id": "ms:eluc:2m:with", "status": "ok", "content": "<answer>CCO</answer>"},
        {"eval_id": "ms:eluc:3m:with", "status": "ok", "content": "<answer>c1ccccc1</answer>"},
        {"eval_id": "ms:eluc:3m:noside", "status": "ok", "content": "<answer>C1=CC=CC=C1</answer>"},
    ]
    resp_path = tmp_path / "preds.jsonl"
    _write_refs(resp_path, preds)
    out = tmp_path / "scored"
    main([
        "score", "--task", "mol-multispectra", "--references", str(ref_path),
        "--responses", str(resp_path), "--out-dir", str(out),
    ])
    summary = json.loads(capsys.readouterr().out)

    assert summary["track1_retrieval"]["r@1"] == pytest.approx(0.5)
    assert summary["track1_retrieval"]["r@5"] == pytest.approx(1.0)
    assert summary["track1_completion"]["mean_cosine"] == pytest.approx(1.0)
    assert summary["marginal_gain"]["gain_1_to_2_ik14"] == pytest.approx(1.0)
    assert summary["marginal_gain"]["gain_1_to_3plus_ik14"] > 0.0
    assert "with_side" in summary["by_ablation_arm"] and "no_side" in summary["by_ablation_arm"]
    assert "with_minus_no_side_ik14" in summary["ablation_delta"]
    assert (out / "summary.json").is_file() and (out / "scores.jsonl").is_file()


def test_retrieval_metrics_and_invalid_reference_rejection(tmp_path: Path) -> None:
    m = score_retrieval_metrics([1, 3, 0, 5])
    assert m["r@1"] == pytest.approx(0.25)
    assert m["r@5"] == pytest.approx(0.75)
    assert m["mrr"] == pytest.approx((1.0 + 1 / 3 + 0.0 + 0.2) / 4)

    bad = tmp_path / "bad.jsonl"
    _write_refs(bad, [{"eval_id": "x", "tier": "tier_z", "track": "track2_elucidation", "modalities": ["ir"]}])
    with pytest.raises(ValueError, match="invalid tier"):
        load_mol_multispectra(bad)
    ref_obj = MultiSpectraReference("a", "tier_a", "track2_elucidation", "CCO", "LFQSCWFLJHTTHZ", "C2H6O")
    assert isinstance(ref_obj, MultiSpectraReference)


def test_rlvr_best_of_n_and_iterative_refinement(tmp_path: Path) -> None:
    import importlib.util

    loop_path = Path(__file__).resolve().parents[2] / "experiments/rl/mol-multispectra-verifier/verifier_loop.py"
    if not loop_path.is_file():
        good = verify_candidate_structure(
            "CCO",
            expected_formula="C2H6O",
            precursor_mz=47.0491,
            adduct="[M+H]+",
            nmr_13c_peaks=[18.2, 58.1],
            ir_peaks=[3350.0, 1050.0],
        )
        bad = verify_candidate_structure(
            "c1ccccc1",
            expected_formula="C2H6O",
            precursor_mz=47.0491,
            adduct="[M+H]+",
            nmr_13c_peaks=[18.2, 58.1],
            ir_peaks=[3350.0, 1050.0],
        )
        assert good["reward"] - bad["reward"] >= 0.15
        return
    spec = importlib.util.spec_from_file_location("mol_verifier_loop", loop_path)
    assert spec and spec.loader
    vmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vmod)

    ik_etoh = verify_candidate_structure("CCO")["inchikey14"]
    assert ik_etoh
    ref = MultiSpectraReference(
        "ms:rl:1", "tier_a", "track2_elucidation", "CCO", ik_etoh, "C2H6O",
        modalities=("msms", "nmr_13c", "ir"),
        spectral_obs={
            "precursor_mz": 47.0491, "adduct": "[M+H]+", "nmr_13c_peaks": [18.2, 58.1], "ir_peaks": [3350.0, 1050.0],
        },
    )
    bon_sum, selected, pairs = vmod.rerank_best_of_n(
        [ref], {"ms:rl:1": ["<answer>c1ccccc1</answer>", "<answer>CCO</answer>"]},
    )
    assert bon_sum["pass1_inchikey14_acc@1"] == 0.0
    assert bon_sum["best_of_n_inchikey14_acc@1"] == 1.0
    assert bon_sum["ik14_gain"] == 1.0
    assert len(pairs) == 1 and pairs[0]["reward_gap"] >= 0.15
    assert selected[0]["content"] == "<answer>CCO</answer>"

    ref_sum, ref_rows = vmod.iterative_refine(
        [ref], {"ms:rl:1": "<answer>c1ccccc1</answer>"}, proposer=lambda _prompt: "<answer>CCO</answer>", max_rounds=2,
    )
    assert ref_sum["round0_inchikey14_acc@1"] == 0.0
    assert ref_sum["final_inchikey14_acc@1"] == 1.0
    assert ref_rows[0]["rounds"] == 1
