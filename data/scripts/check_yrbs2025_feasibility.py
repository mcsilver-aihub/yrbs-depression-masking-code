"""Check whether the 2025 YRBS cycle can be added to the analysis.

Read-only. Nothing in the existing pipeline is touched; results go to
``reports/yrbs2025_feasibility/``.

The 2025 SADC renumbers its ``qn`` items and re-assigns ``record`` IDs, so the
two releases cannot be joined on a key. Every match below is therefore made
from data, never from a copied name list (copied labels once misnamed qn49-qn62):

1. Crosswalk. Each project predictor (2023 SADC ``qnNN``) is matched to the 2025
   column whose yes-count and missing-count reproduce the 2023 column exactly in
   every overlap cycle 2013-2023. Twelve exact integers per item is a fingerprint
   that a wrong column cannot meet by chance, and it also proves CDC did not
   revise the earlier cycles' answers.
2. Completeness. Unweighted share non-missing in 2025 for each matched item,
   against the 80% completeness rule that selected the original cycles.
3. External validity. Weighted 2025 prevalence of qn26-qn29 against CDC's
   published values (Youth Health in Focus 2015-2025, Tables 46-47).
4. Design. Whether each overlap cycle's weight, stratum, and PSU distributions are
   identical across releases, and whether each cycle's weights sum to its n.
5. Race. How the 2025 national file's new Middle Eastern or North African
   (MENA) category is folded into SADC ``race4``, by linking national and SADC
   2025 rows on a fingerprint of rescaled weight, age, sex, grade and qn26-qn29.
6. Sexual identity. Non-missing share of ``sexid`` and ``sexid2`` by cycle.

Usage
-----
    python data/scripts/check_yrbs2025_feasibility.py [--hub-root PATH]

``--hub-root`` defaults to the parent of the project root, where the sibling
``dashboard_datasets`` and ``ai_hub_semantic_layer`` projects live.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "yrbs2025_feasibility"
PROJECT_ITEMS = PROJECT_ROOT / "data" / "project_items.txt"

SADC_2023_REL = Path(
    "dashboard_datasets/datasets/YRBS_2023_Combined_National/source_file/"
    "SADC_2023_Combined_National.MDB.csv"
)
SADC_2025_DIR_REL = Path(
    "ai_hub_semantic_layer/mh_semlayer_pipeline/datasets/YRBS_SADC_2025_National"
)
SADC_2025_DAT = "sadc_2025_national.dat"
SADC_2025_SAS = "2025-SADC-SAS-Input-Program.sas"
NATIONAL_2025_DAT_REL = Path(
    "ai_hub_semantic_layer/mh_semlayer_pipeline/datasets/YRBS_2025_National/"
    "XXH2025_YRBS_Data.dat"
)
# If YRBS_INPUT_DIR is set, all four CDC input files are read from that one folder
# (absolute paths, so joining them to any root returns them unchanged).
INPUT_DIR = os.environ.get("YRBS_INPUT_DIR")
if INPUT_DIR:
    SADC_2025_DIR_REL = Path(INPUT_DIR).resolve()
    NATIONAL_2025_DAT_REL = SADC_2025_DIR_REL / NATIONAL_2025_DAT_REL.name
    SADC_2023_REL = SADC_2025_DIR_REL / SADC_2023_REL.name

OVERLAP_YEARS = (2013, 2015, 2017, 2019, 2021, 2023)
NEW_YEAR = 2025
DESIGN_COLUMNS = ["weight", "stratum", "PSU"]
SADC_MISSING = "."  # SADC fixed-width files code missing values as a period
BLANK_FIELD = ""  # the national file leaves missing values blank
SADC_YES = 1
SADC_FEMALE = 1
SADC_MALE = 2
COMPLETENESS_RULE = 0.80  # cycles were selected for item completeness above 80%
WEIGHT_DECIMALS = 4
LINK_WEIGHT_DECIMALS = 3
MISSING_KEY = -1.0  # stands in for NaN inside a linkage fingerprint
MENA_CODE = 5
PERCENT = 100.0

# 2025 national file fixed-width fields from 2025XXH-SAS-Input-Program.sas:
# name -> (1-based start, width). Q1-Q3 are age, sex, grade.
NATIONAL_FIELDS = {
    "age": (17, 1),
    "sex": (18, 1),
    "grade": (19, 1),
    "qn26": (204, 1),
    "qn27": (205, 1),
    "qn28": (206, 1),
    "qn29": (207, 1),
    "weight": (389, 10),
    "raceeth": (415, 2),
}
LINK_FINGERPRINT = ["weight_key", "age", "sex", "grade", "qn26", "qn27", "qn28", "qn29"]
RACEETH_LABELS = {
    1: "Am Indian/Alaska Native",
    2: "Asian",
    3: "Black",
    4: "Hispanic",
    5: "Middle Eastern/North African",
    6: "Native Hawaiian/PI",
    7: "White",
    8: "Multiple - Hispanic",
    9: "Multiple - Non-Hispanic",
}
RACE4_LABELS = {1: "White", 2: "Black", 3: "Hispanic", 4: "All other races"}

# CDC, Youth Health in Focus 2015-2025, Technical Notes and Data Tables,
# Table 46 (total) and Table 47 (by sex): (item, group, whole percent, unweighted n).
CDC_PUBLISHED: list[tuple[str, str, int, int]] = [
    ("qn26", "Total", 33, 10483),
    ("qn27", "Total", 14, 10454),
    ("qn28", "Total", 12, 10175),
    ("qn29", "Total", 6, 10295),
    ("qn26", "Female", 43, 5132),
    ("qn26", "Male", 24, 5314),
    ("qn27", "Female", 18, 5111),
    ("qn27", "Male", 11, 5307),
    ("qn28", "Female", 15, 4971),
    ("qn28", "Male", 10, 5171),
    ("qn29", "Female", 8, 5045),
    ("qn29", "Male", 5, 5215),
    # Table 49 (by grade)
    ("qn26", "9th", 33, 3014),
    ("qn26", "10th", 34, 2719),
    ("qn26", "11th", 34, 2555),
    ("qn26", "12th", 32, 2158),
    ("qn27", "9th", 15, 3007),
    ("qn27", "10th", 14, 2718),
    ("qn27", "11th", 15, 2538),
    ("qn27", "12th", 13, 2151),
    ("qn28", "9th", 13, 2912),
    ("qn28", "10th", 13, 2665),
    ("qn28", "11th", 12, 2452),
    ("qn28", "12th", 11, 2112),
    ("qn29", "9th", 7, 2948),
    ("qn29", "10th", 7, 2655),
    ("qn29", "11th", 6, 2522),
    ("qn29", "12th", 5, 2134),
]
SADC_GRADES = {"9th": 1, "10th": 2, "11th": 3, "12th": 4}

SAS_LAYOUT_LINE = re.compile(r"^\s*(\w+)\s+(\$\s+)?(\d+)-(\d+)\s*$")
SAS_LABEL_LINE = re.compile(r'^\s*(\w+)="(.*)"\s*$')
QN_NAME = re.compile(r"qn\d+")
PROJECT_QN = re.compile(r"_(qn\d+)$")


@dataclass(frozen=True)
class SasField:
    """One fixed-width field from a SAS ``input`` statement (1-based, inclusive)."""

    name: str
    start: int
    end: int
    is_char: bool


def parse_sas_layout(sas_path: Path) -> list[SasField]:
    """Parse ``name [$] start-end`` lines from a SAS input program.

    Raises:
        OSError: If the program cannot be read.
        ValueError: If no fields are found.
    """
    fields = []
    for line in sas_path.read_text(encoding="latin-1").splitlines():
        match = SAS_LAYOUT_LINE.match(line)
        if match:
            name, dollar, start, end = match.groups()
            fields.append(SasField(name, int(start), int(end), dollar is not None))
    if not fields:
        raise ValueError(f"No input fields parsed from {sas_path}")
    return fields


def parse_sas_labels(sas_path: Path) -> dict[str, str]:
    """Parse ``name="label"`` lines from a SAS input program."""
    labels = {}
    for line in sas_path.read_text(encoding="latin-1").splitlines():
        match = SAS_LABEL_LINE.match(line)
        if match:
            labels[match.group(1)] = match.group(2)
    return labels


def read_fixed_width(
    dat_path: Path, specs: list[tuple[int, int]], names: list[str]
) -> pd.DataFrame:
    """Read numeric fixed-width fields; ``"."`` and blanks become NaN.

    Any other non-numeric content raises, so an unexpected code cannot be
    silently coerced to missing.

    Args:
        dat_path: Fixed-width data file.
        specs: Zero-based, end-exclusive ``(start, end)`` pairs.
        names: Column names, one per spec.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If a field holds non-numeric content.
    """
    return pd.read_fwf(
        dat_path,
        colspecs=specs,
        names=names,
        header=None,
        dtype=float,
        na_values=[SADC_MISSING, BLANK_FIELD],
        keep_default_na=False,
    )


def read_sadc_2025(
    dat_path: Path, layout: list[SasField], columns: list[str]
) -> pd.DataFrame:
    """Read selected numeric columns of the 2025 SADC file.

    Raises:
        KeyError: If a requested column is not in the layout.
    """
    by_name = {f.name: f for f in layout}
    missing = [c for c in columns if c not in by_name]
    if missing:
        raise KeyError(f"Columns not in 2025 SADC layout: {missing}")
    specs = [(by_name[c].start - 1, by_name[c].end) for c in columns]
    return read_fixed_width(dat_path, specs, columns)


def read_national_2025(dat_path: Path) -> pd.DataFrame:
    """Read the fingerprint fields and raceeth from the 2025 national file."""
    specs = [
        (start - 1, start - 1 + width) for start, width in NATIONAL_FIELDS.values()
    ]
    return read_fixed_width(dat_path, specs, list(NATIONAL_FIELDS))


def project_predictors(items_path: Path) -> dict[str, str]:
    """Map each project item name (``name_qnNN``) to its 2023 SADC ``qnNN`` code.

    The names are listed one per line in ``items_path``; the code is the suffix.

    Raises:
        OSError: If the list cannot be read.
    """
    names = items_path.read_text(encoding="utf-8").split()
    return {name: m.group(1) for name in names if (m := PROJECT_QN.search(name))}


def count_fingerprint(frame: pd.DataFrame, column: str) -> tuple[int, ...]:
    """Return (yes count, missing count) for each overlap cycle, flattened."""
    counts = []
    for year in OVERLAP_YEARS:
        values = frame.loc[frame["year"] == year, column]
        counts += [int((values == SADC_YES).sum()), int(values.isna().sum())]
    return tuple(counts)


def build_crosswalk(
    sadc23: pd.DataFrame,
    sadc25: pd.DataFrame,
    predictors: dict[str, str],
    candidates: list[str],
    labels: dict[str, str],
) -> pd.DataFrame:
    """Match each project predictor to the 2025 column with an identical fingerprint.

    Edge cases: an item with no exact match gets ``qn_2025 = None``; an item with
    more than one exact match is reported as ambiguous rather than guessed.
    """
    by_print: dict[tuple[int, ...], list[str]] = {}
    for code in candidates:
        by_print.setdefault(count_fingerprint(sadc25, code), []).append(code)
    rows = []
    for project_col, qn23 in predictors.items():
        matches = by_print.get(count_fingerprint(sadc23, qn23), [])
        status = {0: "no exact match", 1: "matched"}.get(len(matches), "ambiguous")
        match = matches[0] if len(matches) == 1 else None
        rows.append(
            {
                "project_column": project_col,
                "qn_2023": qn23,
                "qn_2025": match,
                "status": status,
                "label_2025": labels.get(match, "") if match else "",
            }
        )
    return pd.DataFrame(rows)


def add_completeness(crosswalk: pd.DataFrame, sadc25: pd.DataFrame) -> pd.DataFrame:
    """Add unweighted non-missing share by cycle and the 2025 completeness flag."""
    out = crosswalk.copy()
    for year in (*OVERLAP_YEARS, NEW_YEAR):
        cycle = sadc25[sadc25["year"] == year]
        out[f"observed_{year}"] = [
            round(float(cycle[c].notna().mean()), 4) if c else np.nan
            for c in out["qn_2025"]
        ]
    out["passes_2025_completeness"] = out[f"observed_{NEW_YEAR}"] >= COMPLETENESS_RULE
    return out


def weighted_prevalence(frame: pd.DataFrame, column: str) -> tuple[float, int]:
    """Return (weighted percent answering yes, unweighted non-missing n)."""
    observed = frame[frame[column].notna()]
    yes = (observed[column] == SADC_YES).astype(float)
    return float(np.average(yes, weights=observed["weight"]) * PERCENT), len(observed)


def check_against_cdc(cycle_2025: pd.DataFrame) -> pd.DataFrame:
    """Compare 2025 weighted prevalences with CDC Tables 46, 47 and 49."""
    groups = {
        "Total": cycle_2025,
        "Female": cycle_2025[cycle_2025["sex"] == SADC_FEMALE],
        "Male": cycle_2025[cycle_2025["sex"] == SADC_MALE],
    }
    for label, code in SADC_GRADES.items():
        groups[label] = cycle_2025[cycle_2025["grade"] == code]
    rows = []
    for item, group, cdc_pct, cdc_n in CDC_PUBLISHED:
        pct, n = weighted_prevalence(groups[group], item)
        rows.append(
            {
                "item": item,
                "group": group,
                "weighted_pct": round(pct, 2),
                "cdc_pct": cdc_pct,
                "n": n,
                "cdc_n": cdc_n,
                "pct_matches": round(pct) == cdc_pct,
                "n_matches": n == cdc_n,
            }
        )
    return pd.DataFrame(rows)


def compare_design(sadc23: pd.DataFrame, sadc25: pd.DataFrame) -> pd.DataFrame:
    """Compare each overlap cycle's design-variable distributions across releases.

    Rows cannot be linked, so each variable is compared as a sorted multiset.
    Stratum and PSU codes are also compared by distinct count, because a
    release may relabel codes without changing the design.
    """
    rows = []
    for year in OVERLAP_YEARS:
        old = sadc23[sadc23["year"] == year]
        new = sadc25[sadc25["year"] == year]
        row: dict[str, object] = {"year": year, "n_2023": len(old), "n_2025": len(new)}
        for col in DESIGN_COLUMNS:
            same = len(old) == len(new) and np.allclose(
                np.sort(old[col].round(WEIGHT_DECIMALS)),
                np.sort(new[col].round(WEIGHT_DECIMALS)),
            )
            row[f"{col}_identical"] = bool(same)
        for col in ("stratum", "PSU"):
            row[f"{col}_distinct_2023"] = old[col].nunique()
            row[f"{col}_distinct_2025"] = new[col].nunique()
        row["weight_sum_2023"] = round(float(old["weight"].sum()), 1)
        row["weight_sum_2025"] = round(float(new["weight"].sum()), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def with_link_key(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a weight key rescaled to mean 1 and fill NaN in fingerprint columns."""
    out = frame.copy()
    out["weight_key"] = (out["weight"] * len(out) / out["weight"].sum()).round(
        LINK_WEIGHT_DECIMALS
    )
    out[LINK_FINGERPRINT[1:]] = out[LINK_FINGERPRINT[1:]].fillna(MISSING_KEY)
    return out


def link_national_to_sadc(
    cycle_2025: pd.DataFrame, national: pd.DataFrame
) -> pd.DataFrame:
    """Link 2025 national and SADC rows whose fingerprint is unique in both files.

    Raises:
        ValueError: If no rows link, or the files differ in size.
    """
    if len(cycle_2025) != len(national):
        raise ValueError(
            f"2025 SADC has {len(cycle_2025):,} rows, national {len(national):,}"
        )
    sadc = with_link_key(cycle_2025).drop_duplicates(LINK_FINGERPRINT, keep=False)
    nat = with_link_key(national).drop_duplicates(LINK_FINGERPRINT, keep=False)
    linked = nat[[*LINK_FINGERPRINT, "raceeth"]].merge(
        sadc[[*LINK_FINGERPRINT, "race4", "race7"]], on=LINK_FINGERPRINT
    )
    if linked.empty:
        raise ValueError("No 2025 national rows linked to SADC; fingerprint invalid")
    return linked


def race_crosswalk(linked: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate national raceeth against SADC race4 for linked rows."""
    raceeth = linked["raceeth"].map(RACEETH_LABELS).fillna("Missing")
    race4 = linked["race4"].map(RACE4_LABELS).fillna("Missing")
    return pd.crosstab(raceeth, race4, margins=True)


def mena_share(national: pd.DataFrame) -> pd.DataFrame:
    """Weighted and unweighted share of MENA students in the 2025 national file."""
    is_mena = (national["raceeth"] == MENA_CODE).astype(float)
    return pd.DataFrame(
        [
            {
                "n_mena": int(is_mena.sum()),
                "unweighted_pct": round(float(is_mena.mean()) * PERCENT, 2),
                "weighted_pct": round(
                    float(np.average(is_mena, weights=national["weight"])) * PERCENT, 2
                ),
            }
        ]
    )


def identity_completeness(frame: pd.DataFrame, release: str) -> pd.DataFrame:
    """Non-missing share of ``sexid`` and ``sexid2`` by cycle."""
    out = frame.groupby("year")[["sexid", "sexid2"]].agg(lambda s: s.notna().mean())
    out = out.round(4).reset_index()
    out.insert(0, "release", release)
    return out


def load_inputs(
    hub_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], list[str]]:
    """Load the 2023 release (2013-2023) and the full 2025 release.

    Returns:
        (2023 SADC overlap rows, 2025 SADC rows, 2025 labels, 2025 qn codes).

    Raises:
        OSError: If an input file cannot be read.
    """
    sas = hub_root / SADC_2025_DIR_REL / SADC_2025_SAS
    layout = parse_sas_layout(sas)
    qn25 = [f.name for f in layout if QN_NAME.fullmatch(f.name) and not f.is_char]
    demo = ["year", "sex", "age", "grade", "race4", "race7", "sexid", "sexid2"]
    sadc25 = read_sadc_2025(
        hub_root / SADC_2025_DIR_REL / SADC_2025_DAT,
        layout,
        demo + DESIGN_COLUMNS + qn25,
    )
    sadc23 = pd.read_csv(hub_root / SADC_2023_REL, low_memory=False)
    sadc23 = sadc23[sadc23["year"].isin(OVERLAP_YEARS)]
    return sadc23, sadc25, parse_sas_labels(sas), qn25


def write_and_print(name: str, table: pd.DataFrame, index: bool = False) -> None:
    """Write a result table to the output directory and echo it."""
    table.to_csv(OUTPUT_DIR / f"{name}.csv", index=index)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(f"\n== {name} ==\n{table.to_string(index=index)}")


def run(hub_root: Path) -> None:
    """Run every check and write the result tables.

    Raises:
        OSError: If an input cannot be read or an output cannot be written.
        ValueError: If linkage fails.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sadc23, sadc25, labels, qn25 = load_inputs(hub_root)
    cycle_2025 = sadc25[sadc25["year"] == NEW_YEAR]
    national = read_national_2025(hub_root / NATIONAL_2025_DAT_REL)

    crosswalk = build_crosswalk(
        sadc23, sadc25, project_predictors(PROJECT_ITEMS), qn25, labels
    )
    write_and_print("crosswalk_2023_to_2025", add_completeness(crosswalk, sadc25))
    write_and_print("cdc_2025_check", check_against_cdc(cycle_2025))
    write_and_print("design_variables_across_releases", compare_design(sadc23, sadc25))

    linked = link_national_to_sadc(cycle_2025, national)
    print(f"\n2025 national rows linked to SADC: {len(linked):,} of {len(national):,}")
    write_and_print("race_2025_raceeth_vs_race4", race_crosswalk(linked), index=True)
    write_and_print("mena_share_2025", mena_share(national))
    write_and_print(
        "sexid_completeness_by_cycle",
        pd.concat(
            [
                identity_completeness(sadc23, "2023"),
                identity_completeness(sadc25, "2025"),
            ]
        ),
    )


def main() -> int:
    """Parse arguments, run the checks, and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hub-root", type=Path, default=PROJECT_ROOT.parent)
    args = parser.parse_args()
    try:
        run(args.hub_root)
    except (OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
