"""Compute center-only TOBIAS scores from the two corrected bigWigs (Figure 2i)."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
from numba import njit, prange
import numpy as np
import pandas as pd
import pyBigWig

from footprint_io import ASSAYS, CELLS, corrected, peaks, region_table, score_track

PAD = 100  # Both correction tools extend the input peaks by 100 bases on each side.


@njit
def score_peak(x, n):
    """Assign each 20–50 bp core only to its center (right middle for even widths)."""
    # Precompute the positive sums for every possible 10–30 bp flank.
    positive = np.empty((len(x) - 29, 21), dtype=np.float32)
    for start in range(len(positive)):
        total = np.float32(0)
        for j in range(30):
            if x[start + j] > 0:
                total += x[start + j]
            if j >= 9:
                positive[start, j - 9] = total

    # Preserve the original float32 accumulation order. Divide by the entire
    # width, including bases that contribute zero to the positive/negative part.
    scores = np.zeros(n, np.float32)
    for start in range(PAD - 25, PAD + n - 10):
        depletion = np.float32(0)
        for width in range(1, 51):
            stop = start + width
            if x[stop - 1] < 0:
                depletion -= x[stop - 1]
            center = start + width // 2 - PAD
            if width < 20 or center < 0 or center >= n:
                continue
            flank = np.float32(0)
            for f in range(10, 31):
                value = (positive[start - f, f - 10] + positive[stop, f - 10]) / np.float32(2 * f)
                flank = max(flank, value)
            scores[center] = max(scores[center], flank + depletion / np.float32(width))
    return scores


@njit(parallel=True)
def score_block(x, starts, ends):
    """Score independent peaks using their original flanking genomic context."""
    offsets = np.empty(len(starts) + 1, dtype=np.int64)
    offsets[0] = 0
    offsets[1:] = np.cumsum(ends - starts)
    packed = np.empty(offsets[-1], dtype=np.float32)
    q95 = np.empty(len(starts), dtype=np.float64)
    for j in prange(len(starts)):
        a, b = starts[j], ends[j]
        part = score_peak(x[a - PAD : b + PAD], b - a)
        packed[offsets[j] : offsets[j + 1]] = part
        ordered = np.sort(part)
        q = 0.95 * (len(part) - 1)
        i = int(q)
        q95[j] = float(ordered[i]) * (1 - (q - i)) + float(ordered[min(i + 1, len(part) - 1)]) * (q - i)
    return packed, offsets, q95


def merged_regions(filename, sizes):
    frame = pd.read_csv(
        filename,
        header=None,
        sep="\t",
        comment="#",
        usecols=[0, 1, 2],
        names=["chrom", "start", "end"],
        dtype={0: str, 1: np.int64, 2: np.int64},
    )
    if frame.empty or (frame.start < 0).any() or (frame.end <= frame.start).any():
        raise ValueError(f"Invalid or empty accessible regions in {filename}")
    regions = []
    for chrom, a, b in frame.sort_values(["chrom", "start", "end"]).itertuples(index=False, name=None):
        if chrom not in sizes or a < PAD or b + PAD > sizes[chrom]:
            raise ValueError(f"Missing chromosome or flanking context at {chrom}:{a}-{b}")
        if regions and regions[-1][0] == chrom and a <= regions[-1][2]:
            regions[-1] = (chrom, regions[-1][1], max(b, regions[-1][2]))
        else:
            regions.append((chrom, a, b))
    return regions


def blocks(regions):
    """Bound each bigWig query to a single chromosome and a short span."""
    group = []
    bases = 0
    for chrom, a, b in regions:
        if group and (group[0][0] != chrom or bases >= 80000 or b - group[0][1] > 1000000):
            yield group
            group, bases = [], 0
        group.append((chrom, a, b))
        bases += b - a
    if group:
        yield group


def score_assay(signal, assay, regions, sizes, destination):
    order = {chrom: i for i, chrom in enumerate(sizes)}
    records = []
    with pyBigWig.open(str(destination), "w") as writer:
        writer.addHeader(list(sizes.items()))
        for group in blocks(sorted(regions, key=lambda r: (order[r[0]], r[1]))):
            chrom = group[0][0]
            left, right = group[0][1] - PAD, group[-1][2] + PAD
            if getattr(pyBigWig, "numpy", 0):
                raw = signal.values(chrom, left, right, numpy=True)
            else:
                raw = np.asarray(signal.values(chrom, left, right), dtype=np.float32)
            if len(raw) != right - left:
                raise ValueError(f"Missing signal on {chrom}:{left}-{right}")
            starts = np.array([a - left for _, a, b in group], dtype=np.int64)
            ends = np.array([b - left for _, a, b in group], dtype=np.int64)
            # Gaps between padded peaks need not be covered. Sparse Tn5 bases
            # within a peak are zero, whereas ACCESSCorrect writes dense values.
            for a, b in zip(starts, ends):
                v = raw[a - PAD : b + PAD]
                if np.isinf(v).any() or (assay == "ACCESS" and np.isnan(v).any()):
                    raise ValueError(f"Incomplete {assay} signal near {chrom}:{left + a}-{left + b}")
            values = np.nan_to_num(raw.astype(np.float32, copy=False), nan=0.0)
            packed, offsets, q95 = score_block(values, starts, ends)
            if not np.isfinite(packed).all() or (packed < 0).any():
                raise ValueError(f"Invalid scores on {chrom}:{left}-{right}")
            for j, (_, a, b) in enumerate(group):
                writer.addEntries(
                    chrom, a, values=packed[offsets[j] : offsets[j + 1]].tolist(), span=1, step=1
                )
                records.append((chrom, a, b, q95[j]))
    with pyBigWig.open(str(destination)) as track:
        if track.header()["nBasesCovered"] != sum(b - a for _, a, b in regions):
            raise ValueError(f"Incomplete output: {destination}")
    return pd.DataFrame(records, columns=["chrom", "start", "end", assay.lower() + "_q95"])


def process(cell):
    folder = region_table(cell).parent
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as work, ExitStack() as stack:
        signals = {m: stack.enter_context(pyBigWig.open(str(corrected(cell, m)))) for m in ASSAYS}
        # Use one header for both outputs. ATACorrect omits mitochondrial
        # contigs even when the input BAM and the edit track include them.
        sizes = signals["ACCESS"].chroms()
        regions = merged_regions(peaks(cell), sizes)
        for chrom in {r[0] for r in regions}:
            if signals["ATAC"].chroms(chrom) != sizes[chrom]:
                raise ValueError(f"Inconsistent chromosome length for {chrom} in {cell}")
        tables = []
        for assay in ASSAYS:
            print(f"{cell} {assay}: scoring {len(regions):,} merged regions", flush=True)
            tmp = Path(work) / score_track(cell, assay).name
            tables.append(score_assay(signals[assay], assay, regions, sizes, tmp))
        keys = ["chrom", "start", "end"]
        paired = tables[0].merge(tables[1], on=keys, how="outer", validate="1:1").sort_values(keys)
        if len(paired) != len(regions) or paired.isna().any().any():
            raise ValueError(f"Region mismatch for {cell}")
        paired.to_csv(Path(work) / region_table(cell).name, index=False, sep="\t")
        for path in [score_track(cell, a) for a in ASSAYS] + [region_table(cell)]:
            (Path(work) / path.name).replace(path)
            print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, help="Default: both cell lines")
    parser.add_argument("--threads", type=int, default=min(8, numba.get_num_threads()))
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    for cell in (args.cell,) if args.cell else CELLS:
        process(cell)
