"""DESI spectroscopic redshift scoring and frozen split checks."""

import json
from pathlib import Path

import pytest

from evalkit.cli import main
from evalkit.datasets import astro_desi
from evalkit.datasets.astro_desi import AstroDesi, SpectrumReference, parse_redshift, regression_metrics


@pytest.mark.parametrize(("content", "expected"), [
    ("0.4125", 0.4125),
    ('"0.4125"', 0.4125),
    ("reasoning</think><answer>0.2500</answer>", 0.25),
    ('<answer>```json\n{"z": 0.785}\n```</answer>', 0.785),
    ('{"value": "1.125"}', 1.125),
    ("", None),
    ("<answer>0.41 z</answer>", None),
    ("<answer>NaN</answer>", None),
    ("1e400", None),
    ('{"z": true}', None),
    ('{"other": 0.5}', None),
])
def test_parse_redshift(content: str, expected: float | None) -> None:
    assert parse_redshift(content) == expected


def test_score_cli_astro_desi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(astro_desi, "TEST_ROWS", 4)
    monkeypatch.setattr(astro_desi, "REFERENCES_SHA256", None)
    refs = tmp_path / "references.jsonl"
    refs.write_text(
        '{"eval_id":"desi:101","reference":0.2}\n'
        '{"eval_id":"desi:102","reference":0.4}\n'
        '{"eval_id":"desi:103","reference":0.6}\n'
        '{"eval_id":"desi:104","reference":0.8}\n',
        encoding="utf-8",
    )
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        '{"eval_id":"desi:101","content":"<answer>0.2</answer>"}\n'
        '{"eval_id":"desi:102","content":"<answer>0.5</answer>"}\n'
        '{"eval_id":"desi:103","content":"<answer>0.6</answer>","status":"truncated"}\n'
        '{"eval_id":"desi:extra","content":"0.1"}\n',
        encoding="utf-8",
    )
    out = tmp_path / "score"
    main(["score", "--task", "astro-desi", "--references", str(refs),
          "--responses", str(responses), "--out-dir", str(out)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["dataset"] == "astro-desi"
    assert summary["protocol"] == "astroclip-desi-v1"
    assert summary["metric"] == "MAD/MAE"
    assert summary["n"] == 4
    assert summary["scored"] == 2
    assert summary["coverage"] == pytest.approx(0.5)
    assert summary["mae"] == pytest.approx(0.05)
    assert summary["mad_mae"] == pytest.approx(2.0)
    assert summary["score"] == pytest.approx(2.0)
    assert summary["r2"] == pytest.approx(0.5)
    assert summary["invalid"] == 1
    assert summary["missing"] == 1
    assert summary["responses"]["unexpected_ids"] == 1
    rows = [json.loads(line) for line in (out / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["eval_id"] for row in rows] == ["desi:101", "desi:102", "desi:103", "desi:104"]
    assert [row["prediction"] for row in rows] == [0.2, 0.5, None, None]


def test_frozen_digest_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refs = tmp_path / "refs.jsonl"
    refs.write_text('{"eval_id":"desi:1","reference":0.25}\n{"eval_id":"desi:2","reference":0.75}\n', encoding="utf-8")
    digest = astro_desi.references_digest([SpectrumReference("desi:1", 0.25), SpectrumReference("desi:2", 0.75)])
    monkeypatch.setattr(astro_desi, "TEST_ROWS", 2)
    monkeypatch.setattr(astro_desi, "REFERENCES_SHA256", digest)
    assert len(AstroDesi().load(refs)) == 2

    refs.write_text('{"eval_id":"desi:1","reference":0.25}\n{"eval_id":"desi:2","reference":0.76}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not the frozen astro-desi test split"):
        AstroDesi().load(refs)


def test_degenerate_regression_metrics() -> None:
    empty = regression_metrics(3, [])
    assert empty["scored"] == 0 and empty["mae"] is None and empty["mad_mae"] is None and empty["r2"] is None
    perfect = regression_metrics(2, [(0.5, 0.5), (0.5, 0.5)])
    assert perfect["mae"] == 0.0 and perfect["r2"] is None and perfect["mad_mae"] is None
    assert perfect["sigma_nmad"] == 0.0 and perfect["outlier_rate_015"] == 0.0
