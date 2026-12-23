"""Small offline check of real commands and file handoffs. No study data required."""
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyBigWig
import pysam

REPO = Path(__file__).resolve().parents[1]
BULK = REPO / "01_process_access"
TFBS = REPO / "02_tfbs_prediction"
MODEL = REPO / "03_accessbpnet"
MOUSE = REPO / "04_single_cell_access_atac"


def build_bam(path, paired=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": c, "LN": 2000} for c in ("chr1", "chr2", "chr8")]}
    with pysam.AlignmentFile(str(path), "wb", header=header) as file:
        for i in range(2 if paired else 1):
            record = pysam.AlignedSegment()
            record.query_name = "example"
            record.reference_id = 0
            record.reference_start = 200 + i * 100
            record.flag = (99, 147)[i] if paired else 0
            record.mapping_quality = 60
            record.cigarstring = "50M"
            record.query_sequence = "C" * 20 + ("T" if not i else "C") + "C" * 29
            record.query_qualities = pysam.qualitystring_to_array("I" * 50)
            record.set_tag("MD", "20C29" if not i else "50")
            if paired:
                record.next_reference_id = 0
                record.next_reference_start = 300 - 100 * i
                record.template_length = 150 if not i else -150
            file.write(record)
    pysam.index(str(path))


def exercise(work):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ACCESS_ATAC_", "SLURM_"))}
    env.update(ACCESS_ATAC_ROOT=str(work), ACCESS_ATAC_THREADS="1",
               MPLCONFIGDIR=str(work / "mpl"), PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]

    def run(*args):
        subprocess.run(args, cwd=work, env=env, check=True)

    data = work / "data"
    out = work / "results"
    fa = data / "GRCh38/GRCh38.primary_assembly.genome.fa"
    fa.parent.mkdir(parents=True)
    fa.write_text("".join(f">{c}\n" + "C" * 2000 + "\n" for c in ("chr1", "chr2", "chr8")))
    pysam.faidx(str(fa))
    # 01: real unextended Tn5 and edit tracks, with the same input used by 03.
    bulk = out / BULK.name
    bam = bulk / "05_subsample/K562.accessatac.bam"
    build_bam(bam)
    filtered = bulk / "02_filter/K562.concurrent.accessatac.bam"
    filtered.parent.mkdir()
    for suffix in ("", ".bai"):
        shutil.copyfile(str(bam) + suffix, str(filtered) + suffix)
    for task in ("3", "7"):
        run("bash", BULK / "06_bam2bw_access_atac.sh", task)
    for task in ("2", "3"):
        run("bash", MODEL / "02_bam2bw.sh", task)
    for assay, position in (("access", 220), ("atac", 204)):
        a = bulk / f"06_bam2bw_access_atac/K562_{assay}_noext.bw"
        b = out / MODEL.name / f"02_bam2bw/K562_{assay}.bw"
        for filename in (a, b):
            with pyBigWig.open(str(filename)) as bw:
                assert bw.values("chr1", position, position + 1) == [1.0], filename

    # 02: simulate an already cached ENCODE file, then run the real TFBS data packer.
    chip = out / TFBS.name / "01_download_peaks"
    (chip / "K562").mkdir(parents=True)
    label = "ENCFF000AAA"
    content = b"chr1\t100\t300\t.\t1\t.\t1\t1\t1\t100\n"
    panel = work / "peaks.tsv"
    panel.write_text(f"cell\tfile_id\tsha256\nK562\t{label}\t{hashlib.sha256(content).hexdigest()}\n")
    env["ACCESS_ATAC_PANEL"] = str(panel)
    with gzip.open(chip / "K562" / f"{label}.bed.gz", "wb") as bed:
        bed.write(content)
    for _ in range(2):
        run(sys.executable, TFBS / "download_peaks.py")
    assert (chip / "tfbs_peaks_metadata.csv").read_text().splitlines() == ["sample,tf", "K562," + label]
    labels = out / TFBS.name / "02_create_labels/K562"
    labels.mkdir(parents=True)
    (labels / f"{label}.labels.tsv").write_text(
        "chrom\tstart\tend\tlabel\nchr1\t100\t356\t1\nchr2\t100\t356\t0\nchr8\t100\t356\t0\n")
    run("bash", TFBS / "03_submit.sh", "0")
    for split in ("train", "valid", "test"):
        with np.load(out / TFBS.name / f"03_prepare_data/K562/{split}/{label}.npz") as arrays:
            assert arrays["seq"].shape == (1, 256, 4)
            if split == "test":
                assert np.isclose(arrays["signal_accessatac_dddss"][0, 120], np.log(2))

    # 04: exercise user-defined sample names, a prealigned pair, and barcode correction.
    env["ACCESS_ATAC_MOUSE_REF"] = str(work / "mouse assembly")
    mouse_fa = Path(env["ACCESS_ATAC_MOUSE_REF"]) / "fasta/genome.fa"
    mouse_fa.parent.mkdir(parents=True)
    shutil.copyfile(fa, mouse_fa)
    pysam.faidx(str(mouse_fa))
    barcode = "CATTCCGTCGACTATG"
    (data / "10xGenomics").mkdir()
    (data / "10xGenomics/737K-cratac-v1.txt").write_text(barcode + "\n")
    with gzip.open(data / "barcodes.fastq.gz", "wt") as handle:
        handle.write(f"@example\n{barcode}\n+\n{'I' * len(barcode)}\n")
    sheet = work / "samples.csv"
    sheet.write_text("sample,fastq_1,fastq_2,barcode\nexample1,,,barcodes.fastq.gz\n")
    env["ACCESS_ATAC_SAMPLES"] = str(sheet)
    env["ACCESS_ATAC_ALIGNMENTS"] = str(work / "prealigned")
    build_bam(work / "prealigned/example1.sorted.bam", paired=True)
    env["ACCESS_ATAC_JOBS"] = "2"
    for step in ("03_correct_barcode", "06_add_barcodes", "08_bam_to_fragment", "09_merge_fragment"):
        run("bash", MOUSE / (step + ".sh"))
    merged = out / MOUSE.name / "09_merge_fragment/merged.fragments.aggregated.tsv.gz"
    with pysam.TabixFile(str(merged)) as handle:
        (row,) = list(handle.fetch("chr1"))
        assert row.split("\t")[:6] == ["chr1", "204", "345", barcode, "1", "220"], row
    # Include a single numeric edit and an empty column, both valid in a fragment table.
    fragments = work / "check.tsv"
    fragments.write_text("chr1\t100\t260\tBC1\t1\t220\nchr1\t270\t400\tBC2\t1\t\n")
    sizes = work / "genome.chrom.sizes"
    sizes.write_text("chr1\t2000\n")
    for kind in ("access", "atac"):
        run(sys.executable, MOUSE / "scripts" / f"fragment_to_bw_{kind}.py",
            "--input_fragments", fragments, "--out_dir", work, "--out_name", kind,
            "--chrom_size_file", sizes)
        with pyBigWig.open(str(work / (kind + ".bw"))) as bw:
            assert bw.chroms("chr1") == 2000
            if kind == "access":
                assert bw.values("chr1", 220, 221) == [1.0]
    print("PASS: bulk tracks, TFBS manifest and tensors, model input tracks, mouse fragments.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="ACCESS smoke ") as folder:
        exercise(Path(folder))
