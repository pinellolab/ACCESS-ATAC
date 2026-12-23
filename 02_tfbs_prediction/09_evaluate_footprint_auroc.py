"""Evaluate matched regional scores for each ENCODE peak file, without motifs."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyBigWig
from sklearn.metrics import auc, roc_auc_score, roc_curve

from footprint_io import CELLS, EVALUATION, EXAMPLES, chip_bed, region_table, score_track, study_panel


def labels_for_regions(left, right, starts, ends, offsets):
    """Use sorted, disjoint regions. All intervals are BED [start, end)."""
    # Counting starts and ends separately correctly handles nested ChIP peaks.
    overlap = np.searchsorted(np.sort(starts), right, side="left") > np.searchsorted(
        np.sort(ends), left, side="right"
    )
    labels = np.zeros(len(left), dtype=np.int8)
    labels[overlap] = -1
    # An invalid summit cannot be positive. Its interval still masks negatives.
    valid = (offsets >= 0) & (offsets < ends - starts)
    summits = starts[valid] + offsets[valid]
    hits = np.searchsorted(left, summits, side="right") - 1
    contained = (hits >= 0) & (summits < right[hits])
    labels[hits[contained]] = 1
    return labels


def prepare_regions(cell):
    regions = pd.read_csv(region_table(cell), sep="\t", float_precision="round_trip")
    with pyBigWig.open(str(score_track(cell, "ACCESS"))) as bw:
        sizes = bw.chroms()
    # Concatenate chromosomes using non-overlapping coordinate ranges. A shared
    # boundary cannot create an overlap with half-open intervals.
    origins = {}
    cursor = 0
    for chrom in sorted(regions.chrom.unique()):
        origins[chrom] = cursor
        cursor += sizes[chrom]
    base = regions.chrom.map(origins).to_numpy(dtype=np.int64)
    left = base + regions.start.to_numpy()
    right = base + regions.end.to_numpy()
    if (
        regions.empty
        or (regions.start < 0).any()
        or (regions.end > regions.chrom.map(sizes)).any()
        or (left >= right).any()
        or (right[:-1] > left[1:]).any()
        or not np.isfinite(regions[["access_q95", "atac_q95"]]).all().all()
    ):
        raise ValueError(f"Invalid region table in {region_table(cell)}")
    return regions, sizes, origins, left, right


def evaluate(record, prepared, out):
    cell, accession = record["cell"], record["file_id"]
    regions, sizes, origins, left, right = prepared
    chip = pd.read_csv(
        chip_bed(record),
        header=None,
        sep="\t",
        comment="#",
        usecols=[0, 1, 2, 9],
        dtype={0: str, 1: np.int64, 2: np.int64, 9: np.int64},
        keep_default_na=False,
    )
    chrom, start, end, offset = (chip[k] for k in (0, 1, 2, 9))
    use = chrom.isin(origins) & (start >= 0) & (start < end) & (end <= chrom.map(sizes))
    origin = chrom[use].map(origins).to_numpy(dtype=np.int64)
    labels = labels_for_regions(
        left, right, origin + start[use].to_numpy(), origin + end[use].to_numpy(), offset[use].to_numpy()
    )
    mask = labels >= 0
    y = labels[mask]
    npos = int(y.sum())
    nneg = len(y) - npos
    if not npos or not nneg:
        raise ValueError(
            f"{cell} {accession} lacks one of the two classes. Check inputs and genome build."
        )
    row = dict(cell=cell, file_id=accession, npos=npos, nneg=nneg, excluded_overlap=int((~mask).sum()))
    example = accession == EXAMPLES[cell]["peak_id"]
    curves = []
    for assay in ("ACCESS", "ATAC"):
        key = assay.lower()
        score = regions[key + "_q95"].to_numpy()[mask]
        row[key + "_auroc"] = roc_auc_score(y, score)
        if example:
            fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
            area = auc(fpr, tpr)
            np.testing.assert_allclose(area, row[key + "_auroc"], atol=1e-10, rtol=0)
            curves.append(
                pd.DataFrame(
                    dict(
                        cell=cell,
                        file_id=accession,
                        method=assay,
                        point=np.arange(len(fpr)),
                        fpr=fpr,
                        tpr=tpr,
                        threshold=thresholds,
                        auroc=area,
                    )
                )
            )
    row["delta_auroc"] = row["access_auroc"] - row["atac_auroc"]
    if example:
        pd.concat(curves, ignore_index=True).to_csv(out / f"{cell}_{accession}_roc.csv", index=False)
    return row


def main():
    records = study_panel()
    EVALUATION.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=EVALUATION) as folder:
        tmp = Path(folder)
        results, summaries = [], []
        for cell in CELLS:
            inputs = prepare_regions(cell)
            panel = [r for r in records if r["cell"] == cell]
            print(f"{cell}: {len(panel)} files, {len(inputs[0]):,} accessible regions", flush=True)
            for i, record in enumerate(panel, 1):
                results.append(evaluate(record, inputs, tmp))
                if i % 100 == 0:
                    print(f"  {i}/{len(panel)}", flush=True)
        table = pd.DataFrame(results)
        for cell, df in table.groupby("cell", sort=False):
            delta = df.delta_auroc.round(12)
            summaries.append(
                dict(
                    cell=cell,
                    n_files=len(df),
                    access_higher=int((delta > 0).sum()),
                    tied=int((delta == 0).sum()),
                    atac_higher=int((delta < 0).sum()),
                    median_access=df.access_auroc.median(),
                    median_atac=df.atac_auroc.median(),
                    median_paired_delta=df.delta_auroc.median(),
                )
            )
        summary = pd.DataFrame(summaries)
        print(summary.to_string(index=False))
        table.to_csv(tmp / "paired_auroc.csv", index=False)
        summary.to_csv(tmp / "auroc_summary.csv", index=False)
        for filename in tmp.iterdir():
            filename.replace(EVALUATION / filename.name)


if __name__ == "__main__":
    main()
