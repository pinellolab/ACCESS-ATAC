"""Shared paths for de novo footprinting and ChIP-seq evaluation. BED coordinates are zero-based, half-open."""

import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from access_paths import CHIP_DIR, DATA, RESULTS
from download_peaks import read_panel, verify

CELLS = ("K562", "HepG2")
ASSAYS = ("ATAC", "ACCESS")
BULK = RESULTS / "01_process_access"
OUT = RESULTS / "02_tfbs_prediction"
CORRECTED = OUT / "07_tobias_correct"
SCORES = OUT / "08_score_center_only"
EVALUATION = OUT / "09_evaluate_footprint_auroc"
CHIP_SIGNALS = DATA / "encode_chipseq/signal_p_value/GRCh38"
with Path(__file__).with_name("footprint_examples.tsv").open(newline="") as handle:
    EXAMPLES = {r["cell"]: r for r in csv.DictReader(handle, delimiter="\t")}


def peaks(cell):
    return BULK / "10_call_peaks" / f"{cell}_accessatac_peaks.filtered.narrowPeak"


def corrected(cell, assay):
    return CORRECTED / cell / f"{cell}_{assay}_corrected.bw"


def score_track(cell, assay):
    return SCORES / cell / f"{cell}_{assay}_TOBIAS_center.bw"


def region_table(cell):
    return SCORES / cell / "region_scores.tsv.gz"


def chip_bed(record):
    bed = CHIP_DIR / record["cell"] / (record["file_id"] + ".bed")
    if not bed.is_file():
        raise FileNotFoundError(f"{bed} is missing. Run 02_tfbs_prediction/download_peaks.py first.")
    verify(bed, record["sha256"])
    return bed


def study_panel():
    """Validate the complete ENCODE benchmark and its example datasets."""
    records = read_panel()
    sizes = {cell: sum(r["cell"] == cell for r in records) for cell in CELLS}
    if sizes != {"K562": 237, "HepG2": 537} or len({r["file_id"] for r in records}) != 774:
        raise ValueError(f"The ENCODE benchmark requires 774 distinct files (237 K562, 537 HepG2). Found {sizes}.")
    ids = {(r["cell"], r["file_id"]) for r in records}
    for cell in CELLS:
        if (cell, EXAMPLES[cell]["peak_id"]) not in ids:
            raise ValueError(f"Missing the example peak file for {cell} in the ENCODE manifest.")
    return records
