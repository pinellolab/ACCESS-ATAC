"""Restore the exact ENCODE ChIP peak panel used for TFBS prediction."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from access_paths import CHIP_DIR, CHIP_PANEL


def read_panel(panel=CHIP_PANEL):
    with panel.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows:
        raise ValueError(f"No ENCODE accessions in {panel}")
    seen = set()
    for r in rows:
        key = r["cell"], r["file_id"]
        if key in seen or key[0] not in ("K562", "HepG2") or not re.fullmatch(r"ENCFF[0-9A-Z]{6}", key[1]):
            raise ValueError(f"Invalid or duplicate accession: {key}")
        if not re.fullmatch("[a-f0-9]{64}", r["sha256"]):
            raise ValueError(f"Missing checksum for {key}")
        seen.add(key)
    return rows


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}. Check the accession and BED sort order.")


# The original locale ordered some equal-start rows differently from byte order.
# Store only their zero-based block starts and permutations, never the peak records.
TIES = json.loads(Path(__file__).with_name("encode_order.json").read_text())


def restore_bytes(source, accession):
    def key(row):
        chrom, start, _ = row.split(b"\t", 2)
        return chrom, int(start), row

    rows = sorted(source, key=key)
    for start, permutation in TIES.get(accession, {}).get("ties", []):
        stop = start + len(permutation)
        block = rows[start:stop]
        if len(block) != len(permutation) or len({key(line)[:2] for line in block}) != 1:
            raise ValueError(f"Unexpected peak coordinates in {accession} at row {start+1}")
        rows[start:stop] = [block[index] for index in permutation]
    return b"".join(rows)


def restore(row, directory):
    accession = row["file_id"]
    parent = directory / row["cell"]
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / f"{accession}.bed"
    if target.exists():
        verify(target, row["sha256"])
        return
    url = f"https://www.encodeproject.org/files/{accession}/@@download/{accession}.bed.gz"
    with TemporaryDirectory(dir=parent) as tmp:
        gz = parent / f"{accession}.bed.gz"
        if not gz.is_file():
            gz = Path(tmp) / "data.gz"
            subprocess.run(["wget", "--tries=4", "--timeout=90", "-O", gz, url], check=True)
        sorted_bed = Path(tmp) / target.name
        with gzip.open(gz, "rb") as source:
            sorted_bed.write_bytes(restore_bytes(source, accession))
        verify(sorted_bed, row["sha256"])
        sorted_bed.replace(target)


def main():
    rows = read_panel()
    for i, record in enumerate(rows, 1):
        restore(record, CHIP_DIR)
        if i % 50 == 0 or i == len(rows):
            print(f"Verified {i}/{len(rows)} ENCODE peak files.")
    # Both arrays index the same complete manifest. Include previously cached files.
    target = CHIP_DIR / "tfbs_peaks_metadata.csv"
    with TemporaryDirectory(dir=CHIP_DIR) as tmp:
        metadata = Path(tmp) / target.name
        with metadata.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["sample", "tf"])
            writer.writerows((r["cell"], r["file_id"]) for r in rows)
        metadata.replace(target)


if __name__ == "__main__":
    main()
