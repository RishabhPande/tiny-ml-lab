import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("paginate_days", Path(__file__).resolve().parents[1] / "scripts/paginate_days.py")
days = importlib.util.module_from_spec(spec)
spec.loader.exec_module(days)


def row(day, note="note"):
    return f"| {day} | [Algo {day}](algorithms/algo-{day}/) | {note} |"


def write_readme(root, rows):
    lines = ["# Title", "", days.HEADING, "", *days.TABLE_HEAD, *rows, "", "## Next", "keep me", ""]
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def numbers(path):
    return [int(m.group(1)) for line in path.read_text(encoding="utf-8").splitlines()
            if (m := days.ROW.match(line))]


def test_readme_keeps_latest_ten_and_pages_hold_every_day(tmp_path):
    write_readme(tmp_path, [row(n) for n in range(1, 24)])
    days.paginate(tmp_path)

    assert numbers(tmp_path / "README.md") == list(range(14, 24))
    pages = [numbers(tmp_path / f"docs/days/page-{p}.md") for p in (1, 2, 3)]
    assert pages == [list(range(1, 11)), list(range(11, 21)), [21, 22, 23]]
    assert "(../../algorithms/algo-1/)" in (tmp_path / "docs/days/page-1.md").read_text(encoding="utf-8")
    assert (tmp_path / "README.md").read_text(encoding="utf-8").endswith("## Next\nkeep me\n")


def test_new_readme_row_moves_into_pages_and_reruns_change_nothing(tmp_path):
    write_readme(tmp_path, [row(n) for n in range(1, 21)])
    days.paginate(tmp_path)
    readme = tmp_path / "README.md"
    text = readme.read_text(encoding="utf-8")
    readme.write_text(text.replace(row(20) + "\n", row(20) + "\n" + row(21) + "\n"), encoding="utf-8")
    days.paginate(tmp_path)

    assert numbers(readme) == list(range(12, 22))
    assert numbers(tmp_path / "docs/days/page-3.md") == [21]
    snapshot = {p: p.read_bytes() for p in tmp_path.rglob("*.md")}
    days.paginate(tmp_path)
    assert snapshot == {p: p.read_bytes() for p in tmp_path.rglob("*.md")}


@pytest.mark.parametrize("rows", [[row(1), row(3)], [row(1), row(1)], [row(1), "a hand-written note"]])
def test_refuses_to_rewrite_when_something_would_be_lost(tmp_path, rows):
    write_readme(tmp_path, rows)
    before = (tmp_path / "README.md").read_bytes()
    with pytest.raises(SystemExit):
        days.paginate(tmp_path)
    assert (tmp_path / "README.md").read_bytes() == before
    assert not (tmp_path / "docs").exists()
