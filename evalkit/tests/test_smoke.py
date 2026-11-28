import subprocess


def test_console_entry_help() -> None:
    result = subprocess.run(["scip-eval", "--help"], check=True, capture_output=True, text=True)
    assert "usage: scip-eval" in result.stdout
    assert "Evaluate scientific projector outputs." in result.stdout
