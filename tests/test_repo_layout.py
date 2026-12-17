import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "results" / "figures"


def test_repository_has_no_local_tool_files():
    assert not (ROOT / ".gitignore").exists()
    assert not (ROOT / ".python-version").exists()


def test_readme_links_every_figure_pdf():
    readme = (ROOT / "README.md").read_text()
    for pdf in sorted(FIGURES.glob("*.pdf")):
        assert f"](results/figures/{pdf.name})" in readme, pdf.name


def test_readme_figure_links_point_to_existing_files():
    readme = (ROOT / "README.md").read_text()
    targets = re.findall(r"\]\((results/figures/[^)]+)\)", readme)
    assert targets
    for target in targets:
        assert (ROOT / target).is_file(), target
