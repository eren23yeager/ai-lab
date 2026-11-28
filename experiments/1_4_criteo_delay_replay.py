"""Describe how conversion-label maturity varies over early Criteo cohorts."""

import csv
import hashlib
import json
from pathlib import Path

import duckdb


def main():
    root = Path(__file__).resolve().parents[1]
    shards = [root / f"data/raw/criteo_attribution_train_{i:04d}.parquet" for i in (0, 1)]
    day_seconds = 86_400
    horizons = (3, 7)
    conn = duckdb.connect(config={"threads": 4})
    conn.execute(
        """
        CREATE TEMP TABLE impressions AS
        SELECT timestamp, uid, click, conversion, conversion_timestamp, filename, file_row_number
        FROM read_parquet(?, filename = true, file_row_number = true)
        """,
        [[str(shard) for shard in shards]],
    )
    rows, cutoff, clicks, invalid = conn.execute(
        """
        SELECT count(*), max(timestamp), count(*) FILTER (WHERE click = 1),
               count(*) FILTER (WHERE click = 1 AND conversion = 1
                   AND conversion_timestamp NOT BETWEEN timestamp AND timestamp + 2592000)
        FROM impressions
        """
    ).fetchone()
    assert invalid == 0
    conn.execute(
        """
        CREATE TEMP TABLE first_clicks AS
        SELECT timestamp, conversion_timestamp - timestamp AS delay_seconds
        FROM impressions
        WHERE click = 1
        QUALIFY row_number() OVER (PARTITION BY uid ORDER BY timestamp, filename, file_row_number) = 1
        """
    )
    summary = []
    for horizon_days in horizons:
        horizon = horizon_days * day_seconds
        complete_days = (cutoff - horizon) // day_seconds
        result = conn.execute(
            """
            SELECT timestamp // 86400 AS cohort_day, count(*) AS users,
                   count(*) FILTER (WHERE delay_seconds BETWEEN 0 AND 3600) AS converted_1h,
                   count(*) FILTER (WHERE delay_seconds BETWEEN 0 AND 86400) AS converted_24h,
                   count(*) FILTER (WHERE delay_seconds BETWEEN 0 AND ?) AS converted_horizon,
                   median(delay_seconds) FILTER (WHERE delay_seconds BETWEEN 0 AND ?) AS median_delay_s
            FROM first_clicks WHERE timestamp < ?
            GROUP BY cohort_day ORDER BY cohort_day
            """,
            [horizon, horizon, complete_days * day_seconds],
        )
        columns = [column[0] for column in result.description]
        cohorts = [dict(zip(columns, row), horizon_days=horizon_days) for row in result.fetchall()]
        reference = cohorts[:2]
        mature_reference = sum(row["converted_horizon"] for row in reference)
        for hours in (1, 24):
            key = f"converted_{hours}h"
            reference_fraction = sum(row[key] for row in reference) / mature_reference
            for row in cohorts:
                rate = row[key] / row["users"]
                row[f"observed_rate_{hours}h"] = rate
                row[f"fraction_of_mature_{hours}h"] = row[key] / row["converted_horizon"]
                row[f"fixed_reference_nowcast_{hours}h"] = rate / reference_fraction
        for row in cohorts:
            row["mature_rate"] = row["converted_horizon"] / row["users"]
        summary.extend(cohorts)

    runs = root / "runs"
    runs.mkdir(exist_ok=True)
    csv_path = runs / "1_4_criteo_delay_replay.csv"
    with csv_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    metadata = {
        "dataset": "https://huggingface.co/datasets/criteo/criteo-attribution-dataset",
        "main_revision": "904188a63cbad78bee43cd26ff5ee4ac77903986",
        "parquet_revision": "a8bfbf89a613394ee996f511f029be3adce84906",
        "duckdb_version": duckdb.__version__,
        "input_files_sha256": {},
        "impressions_in_shards": rows,
        "clicked_impressions_in_shards": clicks,
        "users_with_clicked_impressions": conn.execute("SELECT count(*) FROM first_clicks").fetchone()[0],
        "latest_impression_timestamp_seconds": cutoff,
        "horizons_days": horizons,
        "reference_cohort_days": [0, 1],
        "metrics_csv": str(csv_path.relative_to(root)),
        "time_origin": "First clicked impression per uid within these two shards, using impression time.",
        "cohort_window": "Complete relative days whose full conversion horizon precedes the last impression.",
        "label": "A recorded conversion by the fixed horizon, independent of its attribution flag.",
    }
    for shard in shards:
        with shard.open("rb") as source:
            metadata["input_files_sha256"][str(shard.relative_to(root))] = hashlib.file_digest(source, "sha256").hexdigest()
    (runs / "1_4_criteo_delay_replay.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
