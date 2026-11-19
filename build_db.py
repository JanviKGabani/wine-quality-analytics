"""Load the UCI wine quality CSVs into the three-table SQLite schema and validate them.

Run this first; analysis.py reads the database it produces.
"""
import argparse, sqlite3, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
FEATURES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
    "free_sulfur_dioxide", "total_sulfur_dioxide", "density", "pH", "sulphates", "alcohol",
]


def load_csvs(data_dir: Path) -> pd.DataFrame:
    frames = []
    for kind in ("red", "white"):
        path = data_dir / f"winequality-{kind}.csv"
        if not path.exists():
            sys.exit(f"Missing {path}. See the README for the download command.")
        df = pd.read_csv(path, sep=";")
        df.columns = [c.strip().replace(" ", "_") for c in df.columns]
        df["wine_type"] = kind
        frames.append(df)
    # red first, then white: this ordering fixes wine_id, so dedup keeps the earliest copy
    return pd.concat(frames, ignore_index=True)


def build(db_path: Path, data_dir: Path) -> sqlite3.Connection:
    df = load_csvs(data_dir)
    df.insert(0, "wine_id", range(1, len(df) + 1))

    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript((ROOT / "sql" / "schema.sql").read_text())

    df[["wine_id", "wine_type", "quality"]].to_sql("wine", con, if_exists="append", index=False)
    df[["wine_id"] + FEATURES].to_sql("measurement", con, if_exists="append", index=False)
    con.commit()
    return con


def validate(con: sqlite3.Connection) -> dict:
    q = lambda sql: con.execute(sql).fetchone()[0]
    total = q("SELECT COUNT(*) FROM wine")
    kept = q("SELECT COUNT(*) FROM v_wine_deduplicated")
    clean = q("SELECT COUNT(*) FROM v_wine_clean")

    # Referential and range checks: these should all be zero.
    orphans = q("SELECT COUNT(*) FROM measurement m "
                "LEFT JOIN wine w ON w.wine_id = m.wine_id WHERE w.wine_id IS NULL")
    missing = q("SELECT COUNT(*) FROM wine w "
                "LEFT JOIN measurement m ON m.wine_id = w.wine_id WHERE m.wine_id IS NULL")
    so2_bad = q("SELECT COUNT(*) FROM measurement WHERE free_sulfur_dioxide > total_sulfur_dioxide")
    untiered = q("SELECT COUNT(*) FROM wine w WHERE NOT EXISTS "
                 "(SELECT 1 FROM quality_tier t WHERE w.quality BETWEEN t.min_quality AND t.max_quality)")

    return {
        "rows_loaded": total, "rows_after_dedup": kept, "duplicates_removed": total - kept,
        "duplicate_pct": round(100 * (total - kept) / total, 1), "clean_view_rows": clean,
        "orphan_measurements": orphans, "wines_without_measurements": missing,
        "free_so2_exceeds_total": so2_bad, "wines_outside_any_tier": untiered,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "wine.db"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()

    con = build(Path(args.db), Path(args.data_dir))
    report = validate(con)

    print(f"Built {args.db}\n")
    for k, v in report.items():
        print(f"  {k:28s} {v}")

    print("\nRows per tier (deduplicated):")
    for tier, n, avg in con.execute(
        "SELECT tier, COUNT(*), ROUND(AVG(quality), 2) FROM v_wine_clean GROUP BY tier ORDER BY tier"
    ):
        print(f"  {tier:14s} {n:5d}   mean quality {avg}")

    print("\nRows per wine type (deduplicated):")
    for t, n in con.execute(
        "SELECT wine_type, COUNT(*) FROM v_wine_clean GROUP BY wine_type ORDER BY wine_type"
    ):
        print(f"  {t:6s} {n:5d}")

    assert report["orphan_measurements"] == 0, "orphan measurement rows"
    assert report["wines_without_measurements"] == 0, "wines missing measurements"
    assert report["wines_outside_any_tier"] == 0, "quality score outside every tier"
    assert report["clean_view_rows"] == report["rows_after_dedup"], "clean view lost rows"
    print("\nAll integrity checks passed.")
    con.close()


if __name__ == "__main__":
    main()
