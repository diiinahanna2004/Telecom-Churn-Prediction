
import csv
from pathlib import Path
from collections import Counter

# Project root
ROOT = Path(__file__).resolve().parent

# Original experiment logs
INPUT_FILES = [
    ROOT / "results" / "rama" / "experiment_log.csv",
    ROOT / "results" / "experiment_log.csv",
    ROOT / "dina_experiment_log.csv",
]

# New output file (originals remain unchanged)
OUTPUT_FILE = ROOT / "results" / "consolidated_experiment_log.csv"

all_records = []
all_columns = []
source_counts = Counter()

for file_path in INPUT_FILES:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing log file: {file_path}")

    with open(file_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError(f"Missing CSV headers: {file_path}")

        for column in reader.fieldnames:
            if column not in all_columns:
                all_columns.append(column)

        records = list(reader)

    source_name = file_path.name

    for record in records:
        record["source_file"] = source_name

        if not record.get("contributor"):
            record["contributor"] = (
                "Dina" if source_name == "dina_experiment_log.csv"
                else "Rama"
            )

        all_records.append(record)
        source_counts[source_name] += 1

# Add tracking columns
for column in ["source_file", "contributor"]:
    if column not in all_columns:
        all_columns.append(column)

# Check duplicate experiment IDs without deleting anything
ids = [
    r["experiment_id"]
    for r in all_records
    if r.get("experiment_id")
]

duplicates = [
    experiment_id
    for experiment_id, count in Counter(ids).items()
    if count > 1
]

# Write consolidated log
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=all_columns,
        extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(all_records)

# Verification
with open(OUTPUT_FILE, "r", encoding="utf-8-sig", newline="") as f:
    verified_records = list(csv.DictReader(f))

assert len(verified_records) == len(all_records)

print("\nCONSOLIDATION SUCCESSFUL")
print("=" * 45)

for source, count in source_counts.items():
    print(f"{source}: {count} records")

print("-" * 45)
print(f"Total records: {len(verified_records)}")
print(f"Total columns: {len(all_columns)}")
print(f"Duplicate experiment IDs: {len(duplicates)}")
print(f"Output: {OUTPUT_FILE}")

if duplicates:
    print("\nDuplicate IDs (preserved, not deleted):")
    for experiment_id in duplicates:
        print(experiment_id)
else:
    print("\nAll experiment IDs are unique.")

print("\nOriginal files were not modified.")
