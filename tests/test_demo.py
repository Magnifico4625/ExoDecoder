from pathlib import Path

from exodecoder.__main__ import main
from exodecoder.artifacts import read_json


def test_offline_demo_runs_without_data_dir(tmp_path, capsys):
    out = tmp_path / "demo-run"
    assert main(["demo", "--output", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert '"passed": true' in stdout
    assert '"exact": 8' in stdout
    metrics = read_json(out / "result" / "metrics.json")
    assert metrics["passed"] is True
    assert metrics["counts"] == {"exact": 8, "near": 8, "positive": 8}
    assert (out / "result" / "report.md").is_file()
    assert (out / "result" / "demo.png").is_file()
    # Second run into the same directory must remain idempotent.
    assert main(["demo", "--output", str(out)]) == 0
