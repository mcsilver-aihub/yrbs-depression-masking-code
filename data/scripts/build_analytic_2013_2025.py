"""Build the 2013-2025 analytic file from the CDC 2025 SADC release.

Sample rule: a student is included when weight, stratum, PSU, year, grade,
age, depression, ideation, planning and attempt are all present. The published
rule also required the injurious-attempt item (Q30), which no model uses; the
current rule drops it. The published rule is still checked: on the 2023-release file for
2013-2023 it must reproduce the 68,200 exactly. Sex and race are NOT required;
missing values get an explicit "Missing" level.

Codes: SADC yes = 1 / no = 2 become 1 / 0; age code k becomes k + 11 years
(1 = 12 or younger, 7 = 18 or older); grade code k becomes grade k + 8.
Items come from data/item_map.csv (rows with a 2025 code). Year-aware design
labels: strata_y = year_stratum, psu_y = year_stratum_PSU.

Gate, run before anything is written: the 2013-2023 rows of the new file are
compared with the same rule applied to the 2023-release mapped file, cycle by
cycle: row count, sorted weights, sex/race/age/grade counts, and each item's
yes and missing counts. The only tolerated difference is
``datingforcesex_qn21`` in 2023 (CDC recode to missing). Any other mismatch stops
the build.

Usage (project root):
    .venv/bin/python data/scripts/build_analytic_2013_2025.py
Writes data/analytical_datasets/yrbs_analytic_2013_2025.csv (gitignored) and
reports/build/analytic_file_gate.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "data" / "scripts"))
import check_yrbs2025_feasibility as feas

ITEM_MAP = PROJECT_ROOT / "data" / "item_map.csv"
OUT_FILE = PROJECT_ROOT / "data" / "analytical_datasets" / "yrbs_analytic_2013_2025.csv"
GATE_FILE = PROJECT_ROOT / "reports" / "build" / "analytic_file_gate.csv"

YEARS = (2013, 2015, 2017, 2019, 2021, 2023, 2025)
OLD_YEARS = YEARS[:-1]
EXPECTED_PUBLISHED_N = 68_200  # published analytic sample, 2013-2023 (old rule)
INJURY_ITEM = "suicideatt_injury_qn30"  # required by the published rule only
SADC_YES, SADC_NO = 1, 2
AGE_OFFSET, GRADE_OFFSET = 11, 8
AGE_CODES, GRADE_CODES = range(1, 8), range(1, 5)
SEX_LABELS = {1: "F", 2: "M"}
RACE4_LABELS = {1: "white", 2: "black", 3: "hispanic", 4: "other"}
RACE7_LABELS = {
    1: "AI/AN",
    2: "Asian",
    3: "Black",
    4: "Hispanic",
    5: "NHOPI",
    6: "White",
    7: "Multiple",
}
SEXID2_LABELS = {1: "Heterosexual", 2: "Sexual minority", 3: "Other/Questioning"}
MISSING = "Missing"
REQUIRED = [
    "weight",
    "stratum",
    "PSU",
    "year",
    "grade",
    "age",
    "sad_qn26",
    "thinksuicide_qn27",
    "plansuicide_qn28",
    "suicideattempt_qn29",
]
TOLERATED = {("datingforcesex_qn21", 2023)}  # CDC recoded 2023 responses to missing
WEIGHT_DECIMALS = 4


def recode(values: pd.Series, codes: range, offset: int, name: str) -> pd.Series:
    """Shift SADC ordinal codes to years or grade; raise on an unexpected code.

    Raises:
        ValueError: If a non-missing value is outside ``codes``.
    """
    bad = values.dropna()[~values.dropna().isin(codes)]
    if len(bad):
        raise ValueError(f"{name}: unexpected codes {sorted(bad.unique())}")
    return values + offset


def yes_no(values: pd.Series, name: str) -> pd.Series:
    """SADC 1 = yes / 2 = no to 1.0 / 0.0.

    Raises:
        ValueError: On any other non-missing code.
    """
    if not values.dropna().isin([SADC_YES, SADC_NO]).all():
        raise ValueError(f"{name}: unexpected codes {sorted(values.dropna().unique())}")
    return values.map({SADC_YES: 1.0, SADC_NO: 0.0})


def build_new(
    sadc25: pd.DataFrame,
    item_map: pd.DataFrame,
    qn_column: str = "qn_2025",
    years: tuple[int, ...] = YEARS,
) -> pd.DataFrame:
    """Analytic rows from one SADC release, sample rule applied.

    ``qn_column`` names the item-map column holding that release's question codes
    (``qn_2025`` for the 2025 release, ``qn_2023`` for the 2023 release).
    """
    d = sadc25[sadc25["year"].isin(years)]
    out = d[["year", "weight", "stratum", "PSU"]].copy()
    out["year"] = out["year"].astype(int)
    out["age"] = recode(d["age"], AGE_CODES, AGE_OFFSET, "age")
    out["grade"] = recode(d["grade"], GRADE_CODES, GRADE_OFFSET, "grade")
    out["sex"] = d["sex"].map(SEX_LABELS)
    out["race"] = d["race4"].map(RACE4_LABELS)
    out["race7"] = d["race7"].map(RACE7_LABELS).fillna(MISSING)
    out["sexid2"] = d["sexid2"].map(SEXID2_LABELS)
    for item, code in item_map.dropna(subset=[qn_column])[
        ["item", qn_column]
    ].to_numpy():
        out[item] = yes_no(d[code], item)
    out = out.dropna(subset=REQUIRED)
    out["strata_y"] = (
        out["year"].astype(str) + "_" + out["stratum"].astype(int).astype(str)
    )
    out["psu_y"] = out["strata_y"] + "_" + out["PSU"].astype(int).astype(str)
    return out.reset_index(drop=True)


def build_old(sadc23: pd.DataFrame, item_map: pd.DataFrame) -> pd.DataFrame:
    """The sample rule on the 2023 release (gate reference), coded like the 2025 rows.

    Raises:
        ValueError: If the current rule plus Q30 no longer gives 68,200.
    """
    old = build_new(sadc23, item_map, "qn_2023", OLD_YEARS)
    published = len(old.dropna(subset=[INJURY_ITEM]))
    if published != EXPECTED_PUBLISHED_N:
        raise ValueError(
            f"published rule gives {published:,}, expected {EXPECTED_PUBLISHED_N:,}"
        )
    return old


def counts(frame: pd.DataFrame, column: str) -> dict:
    """Value counts including missing, as a plain dict for comparison."""
    return frame[column].value_counts(dropna=False).sort_index().to_dict()


def gate(new: pd.DataFrame, old: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    """Per-cycle comparison of the new 2013-2023 rows with the old rule's rows."""
    rows = []
    for year in OLD_YEARS:
        n_new, n_old = new[new["year"] == year], old[old["year"] == year]
        checks = {
            "n": (len(n_new), len(n_old)),
            "weights": (
                tuple(n_new["weight"].round(WEIGHT_DECIMALS).sort_values()),
                tuple(n_old["weight"].round(WEIGHT_DECIMALS).sort_values()),
            ),
        }
        for col in ("sex", "race", "age", "grade"):
            checks[col] = (counts(n_new, col), counts(n_old, col))
        for item in items:
            checks[item] = (
                (int((n_new[item] == 1).sum()), int(n_new[item].isna().sum())),
                (int((n_old[item] == 1).sum()), int(n_old[item].isna().sum())),
            )
        for name, (a, b) in checks.items():
            same = a == b
            shown = (a, b) if name not in ("weights",) else ("sorted", "sorted")
            rows.append(
                {
                    "year": year,
                    "check": name,
                    "match": same,
                    "tolerated": (name, year) in TOLERATED,
                    "new": str(shown[0]),
                    "old": str(shown[1]),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    """Build, gate, and write the analytic file."""
    try:
        item_map = pd.read_csv(ITEM_MAP)
        sadc23, sadc25, _, _ = feas.load_inputs(PROJECT_ROOT.parent)
        new = build_new(sadc25, item_map)
        old = build_old(sadc23, item_map)
        items = item_map.dropna(subset=["qn_2025"])["item"].tolist()
        result = gate(new, old, items)
        GATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(GATE_FILE, index=False)
        failed = result[~result["match"] & ~result["tolerated"]]
        if len(failed):
            print(failed.to_string(index=False), file=sys.stderr)
            raise ValueError(f"gate failed on {len(failed)} checks; nothing written")
        new.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"gate: {int(result['match'].sum())}/{len(result)} checks match exactly")
    print(result[~result["match"]].to_string(index=False))
    print(f"\nwrote {len(new):,} rows x {new.shape[1]} columns")
    print(new["year"].value_counts().sort_index().to_string())
    print(
        f"sex missing {new['sex'].isna().sum():,}; race missing {new['race'].isna().sum():,}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
