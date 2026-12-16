import json
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[1] / "scripts" / "notebooks"


def markdown_text(name):
    cells = json.loads((NOTEBOOKS / name).read_text())["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def test_generate_results_notes_describe_the_single_rerun():
    text = markdown_text("generate_results.ipynb")
    assert "backfill" not in text
    assert "original run" not in text
    assert "20,000 shots" in text
    assert "--t 0 --xy-baselines" in text


def test_violation_plot_floor_comment_matches_shot_count():
    source = (NOTEBOOKS / "visualize_results.ipynb").read_text()
    assert "one shot out of 10,000" not in source
