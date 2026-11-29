"""Provenance manifest: SHA-256 of every input, script and output, plus versions.

    write mode (default): hash everything listed below and record the R and
        Python environment in reports/build/manifest.json.
    --check: re-hash the outputs and compare with the stored manifest; exit 1
        and list every output whose bytes changed. Run it after re-running the
        build or the decision-support scripts to prove they reproduce exactly.

Inputs are the raw CDC files and the item map; the 2025 SADC files live outside
the repository (AI_Hub data folder), so their hashes are what a reader matches.

Usage (project root):
    .venv/bin/python src/build/manifest.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HUB_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "data" / "scripts"))
import check_yrbs2025_feasibility as feas

MANIFEST = PROJECT_ROOT / "reports" / "build" / "manifest.json"
CHUNK = 1 << 20
INPUTS = [
    HUB_ROOT / feas.SADC_2025_DIR_REL / feas.SADC_2025_DAT,
    HUB_ROOT / feas.SADC_2025_DIR_REL / feas.SADC_2025_SAS,
    HUB_ROOT / feas.NATIONAL_2025_DAT_REL,
    HUB_ROOT / feas.SADC_2023_REL,
    PROJECT_ROOT / "data" / "project_items.txt",
    PROJECT_ROOT / "data" / "item_map.csv",
]
SCRIPT_GLOBS = [
    "data/scripts/check_yrbs2025_feasibility.py",
    "data/scripts/make_item_map.py",
    "data/scripts/build_analytic_2013_2025.py",
    "src/build/*.py",
    "src/build/*.R",
    "src/build/*.sh",
    "src/decision_support/*.py",
    "src/decision_support/*.R",
    "src/manuscript/*.py",
    "renv.lock",
]
OUTPUT_GLOBS = [
    "reports/build/*.csv",
    "reports/build/tables/*.csv",
    "reports/build/tables/display_items.md",
    "reports/decision_support/*.csv",
    "reports/yrbs2025_feasibility/*.csv",
    "data/analytical_datasets/yrbs_analytic_2013_2025.csv",
    "data/imputed/yrbs2025_imputed_m*.csv",
    "data/imputed/ml/yrbs2025_imputed_m*.csv",
]
NOT_INSTALLED = "not installed"
PYTHON_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "statsmodels",
    "xgboost",
    "optuna",
    "research_pipeline",
    "lxml",
    "matplotlib",
]
R_PACKAGES = ["survey", "mice", "glmnet"]
R_VERSIONS = (
    "cat(R.version.string, sep = '\\n'); "
    "for (p in commandArgs(TRUE)) cat(p, as.character(packageVersion(p)), sep = '\\t', fill = TRUE)"
)


def sha256(path: Path) -> str:
    """SHA-256 hex digest of a file, read in chunks.

    Raises:
        OSError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def expand(globs: list[str]) -> list[Path]:
    """Sorted files matching project-relative globs."""
    return sorted({p for g in globs for p in PROJECT_ROOT.glob(g) if p.is_file()})


def label(path: Path) -> str:
    """Path relative to the project, else inputs/<name> for YRBS_INPUT_DIR files, else
    relative to AI_Hub."""
    if feas.INPUT_DIR and path.parent == Path(feas.INPUT_DIR).resolve():
        return "inputs/" + path.name
    for root, prefix in ((PROJECT_ROOT, ""), (HUB_ROOT, "AI_Hub/")):
        try:
            return prefix + str(path.relative_to(root))
        except ValueError:
            continue
    return "inputs/" + path.name


def package_version(name: str) -> str:
    """Installed version of a Python package, or NOT_INSTALLED.

    The machine learning validation library is optional (run_all.sh skips those
    steps without it), so a missing package is recorded rather than fatal.
    """
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return NOT_INSTALLED


def environment() -> dict[str, object]:
    """Python, package and R versions.

    Raises:
        OSError, subprocess.CalledProcessError: If Rscript cannot be run.
    """
    python = {p: package_version(p) for p in PYTHON_PACKAGES}
    r_out = subprocess.run(
        ["Rscript", "-e", R_VERSIONS, *R_PACKAGES],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    r_packages = dict(line.split("\t") for line in r_out[1:] if "\t" in line)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "python_packages": python,
        "r": r_out[0],
        "r_packages": r_packages,
    }


def write() -> int:
    """Hash inputs, scripts and outputs and write the manifest."""
    missing = [label(p) for p in INPUTS if not p.is_file()]
    if missing:
        raise OSError(f"missing inputs: {missing}")
    manifest = {
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": environment(),
        "inputs": {label(p): sha256(p) for p in INPUTS},
        "scripts": {label(p): sha256(p) for p in expand(SCRIPT_GLOBS)},
        "outputs": {label(p): sha256(p) for p in expand(OUTPUT_GLOBS)},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    counts = {k: len(manifest[k]) for k in ("inputs", "scripts", "outputs")}
    print(f"manifest written: {counts}")
    return 0


def check() -> int:
    """Compare current output hashes with the stored manifest."""
    stored = json.loads(MANIFEST.read_text())["outputs"]
    current = {label(p): sha256(p) for p in expand(OUTPUT_GLOBS)}
    changed = sorted(k for k in stored if k in current and stored[k] != current[k])
    gone = sorted(k for k in stored if k not in current)
    new = sorted(k for k in current if k not in stored)
    for name, items in (("CHANGED", changed), ("MISSING", gone), ("NEW", new)):
        for item in items:
            print(f"{name}  {item}")
    same = len(stored) - len(changed) - len(gone)
    print(f"{same}/{len(stored)} outputs byte-identical to the manifest")
    return 1 if changed or gone else 0


def main() -> int:
    """Dispatch to write or check mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        return check() if args.check else write()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
