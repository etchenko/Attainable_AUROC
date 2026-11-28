"""Copy data and saved results from the reproduction ZIP into this checkout."""

import argparse
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

from _tables import ROOT

BUNDLE_ROOT = "attainable-auc-code"
RESEARCH_PARTS = ("research", "nhanes_2026")
SIMULATION_SUMMARY = ("bootstrap_coverage_2000", "performance.csv")


def input_path(entry):
    parts = PurePosixPath(entry.filename).parts
    if entry.is_dir() or parts[:3] != (BUNDLE_ROOT, *RESEARCH_PARTS) or ".." in parts:
        return None
    suffix = parts[3:]
    if suffix == SIMULATION_SUMMARY or (
        ("raw" in suffix or "outputs" in suffix) and suffix[-1] != "truth.json"
    ):
        return ROOT.joinpath(*parts[1:])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    copied = kept = 0
    with ZipFile(args.bundle) as bundle:
        for entry in bundle.infolist():
            destination = input_path(entry)
            if destination is None:
                continue
            if not destination.resolve().is_relative_to(ROOT):
                raise ValueError(f"Input destination is outside the checkout: {destination}")
            if destination.exists():
                kept += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as source, destination.open("xb") as output:
                copyfileobj(source, output)
            copied += 1
    if not (copied or kept):
        parser.error("The ZIP does not contain the expected reproduction inputs")
    print(f"Copied {copied} input files and kept {kept} existing files.")


if __name__ == "__main__":
    main()
