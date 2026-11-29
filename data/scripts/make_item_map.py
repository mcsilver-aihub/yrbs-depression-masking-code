"""Write data/item_map.csv: the single source for item codes, roles and domains.

One row per project ``_qn`` item (77). Columns:
    item       : project column name
    qn_2023    : SADC 2023-release code
    qn_2025    : SADC 2025-release code, from the count-fingerprint crosswalk
                 blank when CDC no longer harmonizes the item
    label_2025 : 2025 SAS label
    role       : outcome | exposure | behavioral
    domain     : YRBS questionnaire topic section, by 2023-release question
                 number (CDC questionnaire order), with tobacco, alcohol and
                 other drugs grouped as substance use

Inclusion status is NOT stored here; the build derives it by rule (b02_candidates.py).
``datingforcesex_qn21`` maps to 2025 ``qn20`` by hand even though CDC's 2023
recode broke the exact count match.

Usage (project root, after check_yrbs2025_feasibility.py):
    .venv/bin/python data/scripts/make_item_map.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "data" / "scripts"))
import check_yrbs2025_feasibility as feas

CROSSWALK = (
    PROJECT_ROOT / "reports" / "yrbs2025_feasibility" / "crosswalk_2023_to_2025.csv"
)
OUT_FILE = PROJECT_ROOT / "data" / "item_map.csv"
OUTCOMES = {
    "thinksuicide_qn27",
    "plansuicide_qn28",
    "suicideattempt_qn29",
    "suicideatt_injury_qn30",
}
EXPOSURE = "sad_qn26"
D09_MANUAL = {"datingforcesex_qn21": "qn20"}  # set by hand: CDC's 2023 recode
# (first, last) 2023-release question numbers per domain, inclusive
DOMAINS = [
    ((8, 25), "Injury and violence"),
    ((26, 30), "Mental health and suicide"),
    ((31, 55), "Substance use"),
    ((56, 62), "Sexual behavior"),
    ((63, 78), "Weight, diet and physical activity"),
    ((79, 99), "Other health-related behaviors"),
]


def domain_of(qn_2023: str) -> str:
    """Domain for a 2023-release code like ``qn43``.

    Raises:
        ValueError: If the number falls in no domain range.
    """
    number = int(qn_2023.removeprefix("qn"))
    for (first, last), name in DOMAINS:
        if first <= number <= last:
            return name
    raise ValueError(f"{qn_2023}: no domain")


def build_map(crosswalk: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    """Item map from the crosswalk plus the manual datingforcesex mapping."""
    out = crosswalk[["project_column", "qn_2023", "qn_2025"]].rename(
        columns={"project_column": "item"}
    )
    for item, code in D09_MANUAL.items():
        out.loc[out["item"] == item, "qn_2025"] = code
    out["label_2025"] = out["qn_2025"].map(labels)
    out["role"] = [
        "outcome" if i in OUTCOMES else "exposure" if i == EXPOSURE else "behavioral"
        for i in out["item"]
    ]
    out["domain"] = out["qn_2023"].map(domain_of)
    return out


def main() -> int:
    """Write the item map and print domain counts."""
    try:
        crosswalk = pd.read_csv(CROSSWALK)
        sas = PROJECT_ROOT.parent / feas.SADC_2025_DIR_REL / feas.SADC_2025_SAS
        item_map = build_map(crosswalk, feas.parse_sas_labels(sas))
        item_map.to_csv(OUT_FILE, index=False)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"{len(item_map)} items -> {OUT_FILE.relative_to(PROJECT_ROOT)}")
    print(item_map.groupby(["role", "domain"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
