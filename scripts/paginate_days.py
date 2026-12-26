"""Keep the README days table short: latest 10 there, every day in docs/days/.

Add a new day's row to the README table as usual, then run:

    python scripts/paginate_days.py

To fix an older row, edit it in its docs/days/ page and run the same command.
"""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PAGE_SIZE = 10
HEADING = "## 📅 The days"
TABLE_HEAD = ["| Day | Algorithm | One-liner |", "| --- | --- | --- |"]
ROW = re.compile(r"^\| (\d+) \| \[[^\]]+\]\((?:\.\./\.\./)?algorithms/")
NAV_PREFIXES = ("Latest ", "All days:", "Pages:", "[← ", "# The days")


def read_rows(lines):
    """Return {day: row} with README-style links. Refuse unknown lines."""
    rows = {}
    for line in lines:
        match = ROW.match(line)
        if match:
            day = int(match.group(1))
            if day in rows:
                raise SystemExit(f"day {day} is listed twice")
            rows[day] = line.replace("](../../algorithms/", "](algorithms/")
        elif line and line not in TABLE_HEAD and not line.startswith(NAV_PREFIXES):
            raise SystemExit(f"unexpected line in days table: {line!r}")
    return rows


def page_label(days):
    return f"{days[0]}-{days[-1]}" if len(days) > 1 else str(days[0])


def page_links(chunks, current=None):
    return " · ".join(
        f"**{page_label(days)}**" if number == current
        else f"[{page_label(days)}]({'docs/days/' if current is None else ''}page-{number}.md)"
        for number, days in enumerate(chunks, 1)
    )


def paginate(root=ROOT):
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    before, found, rest = text.partition(HEADING + "\n")
    section, next_heading, after = rest.partition("\n## ")
    if not found or not next_heading:
        raise SystemExit("README days section not found")

    folder = root / "docs" / "days"
    rows = {}
    for page in sorted(folder.glob("page-*.md")):
        rows.update(read_rows(page.read_text(encoding="utf-8").splitlines()))
    rows.update(read_rows(section.splitlines()))  # README edits win
    days = sorted(rows)
    if not days or days != list(range(1, days[-1] + 1)):
        raise SystemExit("day numbers must run from 1 with no gaps")

    chunks = [days[i:i + PAGE_SIZE] for i in range(0, len(days), PAGE_SIZE)]
    folder.mkdir(parents=True, exist_ok=True)
    for number, chunk in enumerate(chunks, 1):
        steps = ["[← Back to the README](../../README.md)"]
        if number > 1:
            steps.append(f"[← Previous 10](page-{number - 1}.md)")
        if number < len(chunks):
            steps.append(f"[Next 10 →](page-{number + 1}.md)")
        table = [rows[day].replace("](algorithms/", "](../../algorithms/")
                 for day in chunk]
        lines = [f"# The days: {page_label(chunk)}", "", *TABLE_HEAD, *table,
                 "", f"Pages: {page_links(chunks, number)}", "",
                 " · ".join(steps), ""]
        (folder / f"page-{number}.md").write_text("\n".join(lines), encoding="utf-8")

    latest = days[-PAGE_SIZE:]
    section = "\n".join([
        "", *TABLE_HEAD, *[rows[day] for day in latest], "",
        f"Latest {len(latest)} of {len(days)} days. Older days, 10 to a page:",
        "", f"All days: {page_links(chunks)}", "",
    ])
    readme.write_text(before + HEADING + "\n" + section + next_heading + after,
                      encoding="utf-8")


if __name__ == "__main__":
    paginate()
