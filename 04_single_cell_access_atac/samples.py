"""Resolve a portable sample sheet for Nextflow and downstream barcode steps."""
import argparse
import csv
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from access_paths import DATA, SAMPLES


def samples(required=()):
    with SAMPLES.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = ("sample", "fastq_1", "fastq_2", "barcode")
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"{SAMPLES} must include {fields}")
        rows = []
        ids = set()
        for row in reader:
            name = row["sample"]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name or "") or name in ids:
                raise ValueError(f"Invalid or duplicate sample ID in {SAMPLES}: {name!r}")
            ids.add(name)
            for key in fields[1:]:
                raw = row[key] or ""
                if any(c in raw for c in "\r\n\t"):
                    raise ValueError(f"Invalid path for {name}, column {key}")
                path = DATA / Path(raw).expanduser()
                if key in required and (not path.is_file() or not path.stat().st_size):
                    raise FileNotFoundError(f"{name} {key}: missing or empty file {path}")
                row[key] = str(path)
            rows.append(row)
        if not rows:
            raise ValueError(f"No samples in {SAMPLES}")
        return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["ids", "barcodes", "nextflow"])
    args = parser.parse_args()
    if args.mode == "nextflow":
        rows = samples(("fastq_1", "fastq_2"))
        writer = csv.DictWriter(sys.stdout, fieldnames=["sample", "fastq_1", "fastq_2"],
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    elif args.mode == "barcodes":
        for row in samples(("barcode",)):
            print(row["sample"], row["barcode"], sep="\t")
    else:
        for row in samples():
            print(row["sample"])
