"""Write paper tables using TeX templates."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research" / "nhanes_2026"


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paper_table(output, name, rows):
    """Replace the data rows, keeping the layout and caption from the paper."""
    template = (ROOT / "reproduction" / "templates" / name).read_text()
    (output / name).write_text(template.replace("@@ROWS@@", "\n".join(rows)))
