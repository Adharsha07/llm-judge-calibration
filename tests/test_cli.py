import json

from judgecal.cli import main


def test_report(capsys):
    assert main(["report", "--no-bins"]) == 0
    out = capsys.readouterr().out
    assert "naive judge, one order" in out


def test_report_json(capsys):
    assert main(["report", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["setups"]) == 5
    assert set(data["position_flip_rate"]) == {"naive", "anchored"}


def test_gate(capsys):
    assert main(["gate"]) == 0
    assert "passed" in capsys.readouterr().out


def test_show(capsys):
    assert main(["show", "1"]) == 0
    out = capsys.readouterr().out
    assert "gold" in out and "swap-averaged" in out


def test_show_bad_index(capsys):
    assert main(["show", "9999"]) == 2


def test_small_dataset(capsys):
    assert main(["--items", "120", "report", "--no-bins"]) == 0
