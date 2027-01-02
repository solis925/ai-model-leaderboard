"""Unit tests for scenario preset sensitivity, CLI formatting, and entry points."""

import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import rank_eval
from rank_eval import evaluate_preset_sensitivity, format_leaderboard, run_evaluation
from rank_eval.pipeline import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_preset_sensitivity_matrix_and_symmetry():
    dim_scores = {
        "Alpha": {"D1": 90.0, "D2": 80.0, "D3": 60.0},
        "Beta": {"D1": 75.0, "D2": 92.0, "D3": 70.0},
        "Gamma": {"D1": 65.0, "D2": 70.0, "D3": 95.0},
        "Delta": {"D1": 50.0, "D2": 55.0, "D3": 52.0},
    }
    base = {"D1": 3.0, "D2": 1.0, "D3": 1.0}
    presets = {
        "Same": {"D1": 3.0, "D2": 1.0, "D3": 1.0},
        "Coding": {"D1": 1.0, "D2": 5.0, "D3": 1.0},
        "Reasoning": {"D1": 1.0, "D2": 1.0, "D3": 6.0},
    }
    res = evaluate_preset_sensitivity(dim_scores, base, presets, top_k=2)
    assert res["spearman_vs_baseline"]["Same"] == pytest.approx(1.0)
    assert res["topk_overlap_vs_baseline"]["Same"] == 2
    assert res["top1_model"]["Coding"] == "Beta"
    assert res["top1_model"]["Reasoning"] == "Gamma"
    assert res["summary"]["most_divergent_preset"] in {"Coding", "Reasoning"}

    pw = res["pairwise_spearman"]
    for a in pw:
        assert pw[a][a] == pytest.approx(1.0)
        for b in pw:
            assert pw[a][b] == pw[b][a]


def test_preset_sensitivity_edge_cases():
    with pytest.raises(ValueError):
        evaluate_preset_sensitivity({}, {}, {}, top_k=0)

    small = {"M1": {"D1": 80.0}, "M2": {"D1": 60.0}}
    res = evaluate_preset_sensitivity(
        small,
        {"D1": 1.0},
        {"EmptyWeights": {"D1": 0.0}, "Valid": {"D1": 2.0}},
        top_k=2,
    )
    assert res["spearman_vs_baseline"]["EmptyWeights"] is None
    assert res["spearman_vs_baseline"]["Valid"] is None
    assert res["top1_model"]["EmptyWeights"] is None
    assert res["summary"]["mean_rho_vs_baseline"] is None


def test_format_leaderboard_json_markdown_csv_and_top():
    payload = json.loads((ROOT / "examples" / "synthetic_raw.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    out = run_evaluation(payload, cfg)

    as_json = json.loads(format_leaderboard(out, "json", top=2))
    assert len(as_json["leaderboard"]) == 2
    assert len(out["leaderboard"]) == 6

    as_md = format_leaderboard(out, "markdown", top=3)
    assert "| Rank | Model | Score |" in as_md
    assert "Atlas-Pro" in as_md
    assert "Vertex-Mini" not in as_md

    as_csv = format_leaderboard(out, "csv", top=4)
    rows = list(csv.DictReader(io.StringIO(as_csv)))
    assert len(rows) == 4
    assert rows[0]["model"] == "Atlas-Pro"
    assert "cost_index" in rows[0]
    assert "latency_index" in rows[0]

    with pytest.raises(ValueError):
        format_leaderboard(out, "xml")
    with pytest.raises(ValueError):
        format_leaderboard(out, "json", top=0)


def test_cli_main_formats_output_file_and_version(tmp_path, capsys):
    data_path = str(ROOT / "examples" / "synthetic_raw.json")
    cfg_path = str(ROOT / "config.example.json")

    rc = cli_main(["--data", data_path, "--config", cfg_path, "--format", "markdown", "--top", "3"])
    assert rc == 0
    out_md = capsys.readouterr().out
    assert "| Rank | Model | Score |" in out_md
    assert "Nova-Reasoner" in out_md

    csv_file = tmp_path / "out" / "board.csv"
    rc_csv = cli_main(
        [
            "--data",
            data_path,
            "--config",
            cfg_path,
            "--format",
            "csv",
            "--top",
            "4",
            "--output",
            str(csv_file),
        ]
    )
    assert rc_csv == 0
    assert csv_file.exists()
    rows = list(csv.DictReader(io.StringIO(csv_file.read_text(encoding="utf-8"))))
    assert len(rows) == 4

    with pytest.raises(SystemExit) as exc_ver:
        cli_main(["--version"])
    assert exc_ver.value.code == 0
    assert rank_eval.__version__ in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc_bad:
        cli_main(["--data", data_path, "--config", cfg_path, "--top", "0"])
    assert exc_bad.value.code != 0


def test_cli_module_execution_and_demo_script():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    data_path = str(ROOT / "examples" / "synthetic_raw.json")
    cfg_path = str(ROOT / "config.example.json")

    p_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "rank_eval.pipeline",
            "--data",
            data_path,
            "--config",
            cfg_path,
            "--format",
            "markdown",
            "--top",
            "3",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_cli.returncode == 0
    assert "| Rank | Model | Score |" in p_cli.stdout

    p_ver = subprocess.run(
        [sys.executable, "-m", "rank_eval", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_ver.returncode == 0
    assert rank_eval.__version__ in p_ver.stdout

    p_demo = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "run_demo.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p_demo.returncode == 0
    assert "Gold sweetspots" in p_demo.stdout
    assert "Scenario Preset Sensitivity" in p_demo.stdout


def test_public_exports_and_pipeline_dual_frontier():
    expected = {
        "__version__",
        "log_equate_latency",
        "extract_speed_frontier",
        "find_dual_frontier_sweetspots",
        "evaluate_preset_sensitivity",
        "format_leaderboard",
    }
    assert expected.issubset(set(rank_eval.__all__))

    payload = json.loads((ROOT / "examples" / "synthetic_raw.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    cfg["presets"] = {
        "Equal": {"D1_Agentic": 1.0, "D2_Coding": 1.0, "D3_Reasoning": 1.0},
        "Reasoning": {"D1_Agentic": 1.0, "D2_Coding": 1.0, "D3_Reasoning": 5.0},
    }
    out = run_evaluation(payload, cfg)
    assert "dual_frontier" in out
    assert "Nova-Reasoner" in out["dual_frontier"]["gold_sweetspots"]
    assert "preset_sensitivity" in out
    assert set(out["preset_sensitivity"]["spearman_vs_baseline"].keys()) == {"Equal", "Reasoning"}
