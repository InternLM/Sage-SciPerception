import json
from pathlib import Path
import subprocess

import pytest

from evalkit import cli


def test_console_entry_help() -> None:
    result = subprocess.run(["scip-eval", "--help"], check=True, capture_output=True, text=True)
    assert "usage: scip-eval" in result.stdout
    assert "Evaluate scientific projector outputs." in result.stdout


def test_cli_list_and_doctor_json(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["list", "--json"])
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 29
    assert any(item["task"] == "scits-neu06" for item in listed)
    assert {"task": "hpancreas", "protocol": "scgpt-hpancreas-v1"} in listed
    assert {"task": "micro-bbbc021", "protocol": "bbbc021-moa-v1"} in listed
    assert {"task": "astro-desi", "protocol": "astroclip-desi-v1"} in listed
    assert {"task": "mol3d-qm9", "protocol": "qm9-3d-gap-v1"} in listed
    assert {"task": "nmr-elucidation", "protocol": "alberts-nmr-v1"} in listed
    assert {"task": "weather-era5", "protocol": "weatherbench2-synoptic-v1"} in listed
    assert {"task": "msms-massspecgym", "protocol": "massspecgym-v1"} in listed
    assert {"task": "sensor-pamap2", "protocol": "pamap2-har-subject-disjoint-v1"} in listed
    assert {"task": "med3d-ct", "protocol": "medmnist3d-organ-v1"} in listed
    assert {"task": "em-uhcsdb", "protocol": "uhcsdb-microconstituent-v1"} in listed
    assert {"task": "hep-jetclass", "protocol": "jetclass2-10class-v1"} in listed
    assert {"task": "wsi-pathology", "protocol": "pcam-camelyon16-v1"} in listed
    assert {"task": "audio-beans", "protocol": "beans-enabirds-v1"} in listed
    assert {"task": "eo-eurosat", "protocol": "eurosat-ms-spatial-v1"} in listed
    assert {"task": "cat-oc20", "protocol": "oc20-is2re-ood-v1"} in listed
    assert {"task": "mol-multispectra", "protocol": "mol-multispectra-v1"} in listed
    assert {"task": "video-livecell", "protocol": "livecell-timelapse-v1"} in listed
    assert {"task": "pde-well", "protocol": "the-well-trl2d-tcool-v1"} in listed
    assert {"task": "neuro-fmri", "protocol": "abide-pcp-cc400-v1"} in listed
    assert {"task": "epi-encode", "protocol": "encode-k562-chromatin-v1"} in listed

    cli.main(["doctor", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["datasets"] == 29
    assert report["packages"]["evalkit"] or report["packages"]["scipkit"]
    assert "optional_modules" in report


def test_cli_score_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "score_files",
        lambda *a, **kw: {
            "summary": {
                "task": "scits-neu06",
                "protocol": "scits-neu06-v1",
                "metric": "Macro-F1",
                "score": 0.7201,
                "scope": "full frozen test set",
            },
            "metrics": {},
            "rows": [],
        },
    )
    refs = tmp_path / "refs.jsonl"
    resps = tmp_path / "resps.jsonl"
    refs.touch()
    resps.touch()
    cli.main(["score", "--task", "scits-neu06", "--references", str(refs), "--responses", str(resps),
              "--format", "markdown"])
    out = capsys.readouterr().out
    assert "| `scits-neu06` | `scits-neu06-v1` | Macro-F1 | 0.7201 | full frozen test set |" in out
