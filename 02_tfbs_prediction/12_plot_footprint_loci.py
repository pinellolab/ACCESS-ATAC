"""Figure 2l. Extract the two selected 301 bp windows and render separate panels."""

import argparse
import hashlib
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyBigWig
from matplotlib import font_manager
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from footprint_io import (
    CELLS,
    CHIP_SIGNALS,
    EXAMPLES,
    OUT,
    chip_bed,
    corrected,
    score_track,
    study_panel,
)

DEST = OUT / "12_plot_footprint_loci"


def chip_signal(example, download):
    """Use the same pooled GRCh38 p-value signal as the IDR peak file."""
    path = CHIP_SIGNALS / (example["signal_id"] + ".bigWig")
    candidate = path
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Supply the file or run with --download.")
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate = path.with_suffix(".bigWig.part")
        subprocess.run(
            ["wget", "-c", "--tries=5", "--timeout=120", "-O", str(candidate), example["download"]],
            check=True,
        )
    if candidate.stat().st_size != int(example["size"]):
        raise ValueError(f"Incorrect ENCODE file size for {candidate}")
    md5 = hashlib.md5(usedforsecurity=False)
    with candidate.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            md5.update(block)
    if md5.hexdigest() != example["md5"]:
        raise ValueError(f"ENCODE MD5 mismatch for {candidate}. Check the file before retrying.")
    if candidate != path:
        candidate.replace(path)
    return path


def read_locus(cell, panel, download):
    record = EXAMPLES[cell]
    chrom = record["chrom"]
    summit = int(record["summit0"])
    start, end = summit - 150, summit + 151
    peak_file = chip_bed(panel[cell, record["peak_id"]])
    peaks = pd.read_csv(peak_file, sep="\t", header=None, comment="#", usecols=[0, 1, 2, 9])
    matches = (
        (peaks[0] == chrom) & (peaks[1] + peaks[9] == summit) & (peaks[9] >= 0) & (summit < peaks[2])
    )
    if not matches.any():
        raise ValueError(f"The specified IDR summit is missing from {peak_file}.")
    files = dict(
        atac_signal=corrected(cell, "ATAC"),
        atac_score=score_track(cell, "ATAC"),
        access_signal=corrected(cell, "ACCESS"),
        access_score=score_track(cell, "ACCESS"),
        chip_signal=chip_signal(record, download),
    )
    signals = {}
    chrom_size = None
    for key, path in files.items():
        with pyBigWig.open(str(path)) as reader:
            size = reader.chroms(chrom)
            if size is None or (chrom_size is not None and size != chrom_size):
                raise ValueError(f"Chromosome mismatch for {path}")
            chrom_size = size
            x = np.asarray(reader.values(chrom, start, end), dtype=float)
        # Unrecorded bases in sparse ATACorrect tracks are drawn as blank bars.
        if x.size != 301 or np.isinf(x).any() or (key != "atac_signal" and np.isnan(x).any()):
            raise ValueError(
                f"Incomplete window in {path}. Check the reference and accessible peak set."
            )
        signals[key] = x
    position = np.arange(start, end)
    igv = f"{chrom}:{start + 1}-{end}"
    data = pd.DataFrame(
        dict(cell=cell, igv=igv, chrom=chrom, pos0=position, offset_bp=position - summit, **signals)
    )
    row = SimpleNamespace(
        cell=cell,
        tf=record["tf"],
        signal_id=record["signal_id"],
        chrom=chrom,
        window_start=start,
        window_end=end,
        summit=summit,
    )
    sig = np.r_[signals["atac_signal"], signals["access_signal"]]
    fp = np.r_[signals["atac_score"], signals["access_score"]]
    chip = signals["chip_signal"]
    if np.nanmax(sig) <= 0 or fp.max() <= 0 or chip.max() <= 0 or min(fp.min(), chip.min()) < 0:
        raise ValueError(f"Unexpected track range at {igv}")
    low, high = -ceiling(-np.nanmin(sig)), ceiling(np.nanmax(sig))
    spec = dict(
        sig_ticks=[low, 0, high]
        if low < 0 and -low / high > 0.23
        else [low, high]
        if low < 0
        else [0, high],
        fp_ticks=[0, ceiling(fp.max()) / 2, ceiling(fp.max())],
        chip_ticks=[0, ceiling(chip.max()) / 2, ceiling(chip.max())],
    )
    return dict(row=row, signals=signals, spec=spec, data=data)


# Embed the manuscript Helvetica collection where available. Else use the
# standard PDF Helvetica fonts without requiring a platform-specific path.
regular, bold = "Helvetica", "Helvetica-Bold"
try:
    font_path = Path(font_manager.findfont("Helvetica", fallback_to_default=False))
except ValueError:
    font_path = None
if font_path and font_path.name == "Helvetica.ttc":
    for name, index in [("FigHelvetica", 0), ("FigHelveticaBold", 1)]:
        pdfmetrics.registerFont(TTFont(name, str(font_path), subfontIndex=index))
    regular, bold = "FigHelvetica", "FigHelveticaBold"


def ceiling(v):
    # Round a shared axis outwards, preserving small values and the full dynamic range.
    if v <= 0:
        return 0.0
    unit = 10.0 ** np.floor(np.log10(v))
    return next(
        t * unit for t in (1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10) if t * unit >= v
    )


green, purple, blue = "#238b45", "#6a51a3", "#4575b4"
black, band = "#161616", "#fff0bf"
rows = [
    ("atac_signal", "sig_ticks", green, ("Bias-corrected", "ATAC signal")),
    ("atac_score", "fp_ticks", green, ("ATAC", "footprint score")),
    ("access_signal", "sig_ticks", purple, ("Bias-corrected", "ACCESS signal")),
    ("access_score", "fp_ticks", purple, ("ACCESS", "footprint score")),
    ("chip_signal", "chip_ticks", blue, ("ChIP-seq", "−log₁₀(P)")),
]
# Dimensions in points, sized for the space beside panels i–k.
HEIGHT, WIDTH, LEFT, LABELS = 198, 137, 15, 46
TOP, ROW_H, ROW_GAP = 175, 26.4, 5.35


def txt(c, x, y, s, size, align="center", heavy=False):
    c.setFillColor(HexColor(black))
    c.setFont(bold if heavy else regular, size)
    draw = {"center": c.drawCentredString, "right": c.drawRightString, "left": c.drawString}[align]
    draw(x, y, s)


def line(c, x1, y1, x2, y2, width=0.35, color=black):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)


def range_arrow(c, x, y, width):
    line(c, x, y, x + width, y, 0.36)
    c.setFillColor(HexColor(black))
    for end, direction in ((x, 1), (x + width, -1)):
        p = c.beginPath()
        p.moveTo(end, y)
        p.lineTo(end + 3.35 * direction, y + 1.32)
        p.lineTo(end + 2.62 * direction, y)
        p.lineTo(end + 3.35 * direction, y - 1.32)
        p.close()
        c.drawPath(p, stroke=0, fill=1)


def draw_track(c, x0, y0, values, ticks, color, is_signal):
    lo, hi = ticks[0], ticks[-1]
    assert lo <= np.nanmin(values) <= np.nanmax(values) <= hi
    dx = WIDTH / len(values)

    def yy(v):
        return y0 + (float(v) - lo) * ROW_H / (hi - lo)

    base = yy(0)
    c.setFillColor(HexColor(color))
    p = c.beginPath()
    if is_signal:
        # Signed, one-base bars. Sparse, unrecorded bases are left blank.
        for i, value in enumerate(values):
            if not np.isfinite(value) or value == 0:
                continue
            y = yy(value)
            p.rect(x0 + i * dx, min(base, y), dx, abs(y - base))
        line(c, x0, base, x0 + WIDTH, base, 0.23, color)
    else:
        # One continuous step polygon avoids seams between adjacent bases.
        p.moveTo(x0, base)
        prev = None
        for i, value in enumerate(values):
            if value == prev:
                continue
            if prev is not None:
                p.lineTo(x0 + i * dx, yy(prev))
            p.lineTo(x0 + i * dx, yy(value))
            prev = value
        p.lineTo(x0 + WIDTH, yy(values[-1]))
        p.lineTo(x0 + WIDTH, base)
        p.close()
    c.drawPath(p, fill=1, stroke=0)
    line(c, x0, y0, x0, y0 + ROW_H, 0.38)
    for v in ticks:
        line(c, x0 - 1.4, yy(v), x0, yy(v), 0.32)
        txt(c, x0 - 2.4, yy(v) - 1.43, f"{v:g}", 4.45, "right")


def draw_column(c, x0, locus):
    r, spec = locus["row"], locus["spec"]
    center = x0 + WIDTH / 2

    def xx(bp):
        return x0 + WIDTH * (bp - r.window_start) / (r.window_end - r.window_start)

    txt(c, center, 191.25, f"{r.cell} ({r.tf})", 6.7, heavy=True)
    txt(c, center, 183.5, f"{r.chrom}:{r.window_start + 1:,}-{r.window_end:,}", 5.3)
    range_arrow(c, x0, 179.6, WIDTH)
    # Keep the highlight behind the data so all three track colors are unchanged.
    c.setFillColor(HexColor(band))
    c.rect(xx(r.summit - 5), 15.5, xx(r.summit + 6) - xx(r.summit - 5), TOP - 15.5, stroke=0, fill=1)
    for j, (name, scale, color, _) in enumerate(rows):
        bottom = TOP - ROW_H - j * (ROW_H + ROW_GAP)
        draw_track(
            c,
            x0,
            bottom,
            locus["signals"][name],
            spec[scale],
            color,
            name in {"atac_signal", "access_signal"},
        )
    # The midpoint of the base at offset zero coincides with the triangle tip.
    y = 14.25
    line(c, x0, y, x0 + WIDTH, y, 0.32, "#777777")
    for pos in (x0, x0 + WIDTH):
        line(c, pos, y, pos, y - 1.8, 0.34, "#777777")
    c.setFillColor(HexColor(blue))
    p = c.beginPath()
    p.moveTo(center, y + 1.8)
    p.lineTo(center - 2.65, y - 2.6)
    p.lineTo(center + 2.65, y - 2.6)
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    txt(c, x0, 4.75, "-150 bp", 4.85, "left")
    txt(c, center, 4.65, "ChIP-seq summit", 5.3)
    txt(c, x0 + WIDTH, 4.75, "+150 bp", 4.85, "right")


def render(locus, target):
    right = LEFT + WIDTH
    c = canvas.Canvas(str(target), pagesize=(right + LABELS, HEIGHT), pageCompression=1, invariant=1)
    r = locus["row"]
    c.setTitle(f"Figure 2l | {r.cell} {r.tf}")
    c.setAuthor("ACCESS-ATAC")
    c.setSubject("GRCh38 | 301 bp | Center-only TOBIAS scores and pooled ENCODE ChIP-seq signal p-value")
    draw_column(c, LEFT, locus)
    for j, (_, _, _, label) in enumerate(rows):
        y = TOP - ROW_H / 2 - j * (ROW_H + ROW_GAP)
        txt(c, right + 4, y + 1.0, label[0], 5.23, "left")
        if j != 4:
            txt(c, right + 4, y - 5.05, label[1], 5.23, "left")
        else:
            # Typeset base 10 without relying on Unicode subscript glyphs.
            first = "−log" if regular == "FigHelvetica" else "-log"
            txt(c, right + 4, y - 5.05, first, 5.23, "left")
            next_x = right + 4 + pdfmetrics.stringWidth(first, regular, 5.23)
            txt(c, next_x, y - 6.1, "10", 3.55, "left")
            txt(
                c,
                next_x + pdfmetrics.stringWidth("10", regular, 3.55) + 0.42,
                y - 5.05,
                "(P)",
                5.23,
                "left",
            )
    c.showPage()
    c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing signal p-value tracks from ENCODE (2.42 GB total).",
    )
    args = parser.parse_args()
    panel = {(r["cell"], r["file_id"]): r for r in study_panel()}
    examples = [read_locus(cell, panel, args.download) for cell in CELLS]
    data_dir = DEST / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for loc in examples:
        r = loc["row"]
        stem = f"{r.cell}_{r.tf}_{r.signal_id}"
        pdf = DEST / f"fig2l_{stem}.pdf"
        render(loc, pdf)
        loc["data"].to_csv(data_dir / f"{stem}_301bp.csv", index=False)
        values = loc["signals"]
        summary.append(
            dict(
                **vars(r),
                peak_id=EXAMPLES[r.cell]["peak_id"],
                access_max_offset=int(np.argmax(values["access_score"]) - 150),
                atac_max_offset=int(np.argmax(values["atac_score"]) - 150),
            )
        )
        print(pdf)
    table = pd.DataFrame(summary)
    table.to_csv(DEST / "selected_loci.csv", index=False)
    names = table.cell + "_" + table.tf + "_" + table.signal_id
    for lo, hi, label in [
        (table.window_start, table.window_end, "windows"),
        (table.summit, table.summit + 1, "summits"),
    ]:
        bed = pd.DataFrame(dict(chrom=table.chrom, start=lo, end=hi, name=names))
        bed.to_csv(data_dir / f"selected_{label}.bed", sep="\t", index=False, header=False)


if __name__ == "__main__":
    main()
