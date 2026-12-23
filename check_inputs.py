"""Report missing prerequisites without downloading data or starting a job."""
import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys

import access_paths as paths

sys.path.insert(0, str(paths.MOUSE))
sys.path.insert(0, str(paths.REPO / "02_tfbs_prediction"))
from samples import samples
from download_peaks import read_panel

CELLS = ("HepG2", "K562")
COMMANDS = {
    "access": "python3 bash awk sort shuf gzip wget samtools bgzip tabix bedtools "
              "bedGraphToBigWig deamtools computeMatrix plotHeatmap multiBamSummary "
              "multiBigwigSummary plotCorrelation",
    "bulk-align": "bwameth.py samtools bwa",
    "macs2": "macs2 bedtools",
    "rgt": "rgt-motifanalysis",
    "tfbs": "bedtools",
    "tobias": "TOBIAS",
    "footprints": "wget",
    "chrombpnet": "chrombpnet modisco tomtom bedtools samtools",
    "nextflow": "nextflow java",
    "r": "Rscript python3",
}
IMPORTS = {
    "access": "numpy pandas scipy numba polars pyBigWig pyfaidx pysam pybedtools pyranges "
              "sklearn Bio h5py hdf5plugin logomaker matplotlib seaborn tqdm ipykernel",
    "footprints": "numpy pandas numba pyBigWig sklearn matplotlib reportlab",
    "tfbs": "torch pandas pyfaidx pyranges sklearn",
    "chrombpnet": "chrombpnet tensorflow tensorflow_probability deepdish deeplift shap "
                  "pyBigWig pyfaidx pybedtools h5py modisco weasyprint",
}
STAGES = ["bulk", "bulk-fastq", "tss", "chip", "tfbs", "footprints", "model", "motifs", "variants",
          "mouse", "aligned", "archr", "rna", "rgt-human", "rgt-mouse"]


def inputs(stage):
    d = paths.DATA
    genome = d / "GRCh38/GRCh38.primary_assembly.genome.fa"
    if stage in ("bulk", "tfbs", "model", "footprints"):
        yield genome
        yield Path(str(genome) + ".fai")
        yield d / "Blacklist/hg38-blacklist.v2.bed"
    if stage in ("bulk", "model"):
        yield d / "GRCh38/core.chrom.sizes"
        yield d / "GRCh38/GRCh38.primary_assembly.chrom.sizes"
    if stage in ("tfbs", "model"):
        yield paths.REPO / "03_accessbpnet/fold_0.json"
    if stage == "bulk-fastq":
        yield d / "GRCh38/hg38_core.fa"
        for cell, replicate in [("K562", 1), ("K562", 2), ("HepG2", 3)]:
            yield paths.FASTQ / f"062424_{cell}_concurrent_ACCESS-ATAC_rep{replicate}.dedup.fastq.gz"
    if stage == "bulk":
        for cell in CELLS:
            yield d / "Concurrent_ACCESS_ATAC" / f"062424_{cell}_concurrent_ACCESS-ATAC.dedup.hg38_core.bam"
            yield d / "encode_atac" / f"{cell}.bam"
    if stage == "tss":
        yield paths.TSS
    if stage == "chip":
        rows = read_panel()
        print("Panel:", len(rows), "peak files")
        yield paths.CHIP_PANEL
    if stage == "footprints":
        # This branch uses the ACCESS-ATAC library for both readouts.
        bulk = paths.RESULTS / "01_process_access"
        for cell in CELLS:
            yield bulk / "05_subsample" / f"{cell}.accessatac.bam"
            yield bulk / "05_subsample" / f"{cell}.accessatac.bam.bai"
            yield bulk / "06_bam2bw_access_atac" / f"{cell}_access_noext.bw"
            yield bulk / "10_call_peaks" / f"{cell}_accessatac_peaks.filtered.narrowPeak"
        for row in read_panel():
            yield paths.CHIP_DIR / row["cell"] / (row["file_id"] + ".bed")
    if stage == "tfbs":
        yield paths.CHIP_DIR / "tfbs_peaks_metadata.csv"
        for row in read_panel():
            yield paths.CHIP_DIR / row["cell"] / (row["file_id"] + ".bed")
        for cell in CELLS:
            for assay in ("atac", "access"):
                yield paths.RESULTS / "01_process_access/06_bam2bw_access_atac" / f"{cell}_{assay}_noext.bw"
    if stage == "model":
        for cell in CELLS:
            yield paths.RESULTS / "01_process_access/02_filter" / f"{cell}.concurrent.accessatac.bam"
    if stage == "motifs":
        for fmt in ("jaspar", "meme"):
            yield d / "Motifs" / f"JASPAR2026_CORE_vertebrates_non-redundant_pfms_{fmt}.txt"
    if stage == "variants":
        yield paths.VARIANT_SCORER / "src/variant_scoring.py"
        yield d / "Liver_caQTL/caQTL_variants_overlappingPeaks_LD-r2-0.8_withLead.bed"
        yield d / "Liver_caQTL/background_variants_overlapping_non-caPeaks.bed"
    if stage in ("mouse", "aligned", "archr"):
        yield paths.MOUSE_REF / "fasta/genome.fa"
        yield paths.MOUSE_REF / "fasta/genome.fa.fai"
        yield d / "10xGenomics/737K-cratac-v1.txt"
    if stage in ("mouse", "aligned"):
        if stage == "mouse":
            yield paths.NF_PIPELINE / "main.nf"
        for row in samples():
            yield Path(row["barcode"])
            if stage == "mouse":
                yield Path(row["fastq_1"])
                yield Path(row["fastq_2"])
            else:
                yield paths.ALIGNMENTS / (row["sample"] + ".sorted.bam")
    if stage == "archr":
        yield paths.MOUSE_REF / "fasta/genome.chrom.sizes"
        yield paths.MOUSE_REF / "genes/genes.gtf.gz"
        yield paths.MOUSE_REF / "regions/tss.bed"
        yield paths.RNA_REF
        yield Path(os.environ.get("ACCESS_ATAC_MACS2") or shutil.which("macs2") or "macs2")
    if stage == "rna":
        matrix = d / "scRNA_mouse_airway/GSE103354_Trachea_droplet_UMIcounts.txt"
        yield matrix if matrix.exists() else Path(str(matrix) + ".gz")
    if stage.startswith("rgt-"):
        organism = "mm39" if stage == "rgt-mouse" else "hg38"
        yield paths.RGT_DIR / "data.config"
        yield paths.RGT_DIR / organism / f"genome_{organism}.fa"
        yield paths.RGT_DIR / "motifs/jaspar_vertebrates.mtf"
        yield from required_pwms()


def required_pwms():
    mtf = paths.RGT_DIR / "motifs/jaspar_vertebrates.mtf"
    if mtf.is_file():
        with mtf.open() as handle:
            for line in handle:
                if not line.startswith("#") and line.strip():
                    yield mtf.parent / "jaspar_vertebrates" / (line.split("\t")[1] + ".pwm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", choices=COMMANDS)
    parser.add_argument("--inputs", nargs="+", choices=STAGES)
    args = parser.parse_args()
    if not (args.inputs or args.tools):
        parser.print_help()
        return 0
    problems = []
    if args.tools:
        for name in COMMANDS[args.tools].split():
            command = os.environ.get("ACCESS_ATAC_MACS2", name) if name == "macs2" else name
            if not shutil.which(command):
                problems.append("executable " + command)
        if args.tools == "tobias" and shutil.which("TOBIAS"):
            import subprocess
            for cmd in ("ATACorrect", "ACCESSCorrect"):
                probe = subprocess.run(["TOBIAS", cmd, "--help"], capture_output=True, text=True)
                if probe.returncode or cmd not in probe.stdout:
                    problems.append(f"TOBIAS {cmd} (see the pinned ACCESS-ATAC fork)")
        for name in IMPORTS.get(args.tools, "").split():
            if find_spec(name) is None:
                problems.append("Python module " + name)
    for stage in args.inputs or []:
        try:
            files = list(inputs(stage))
            missing = [str(f) for f in files if not f.is_file() or f.stat().st_size == 0]
            if stage == "archr" and files[-1].is_file() and not os.access(files[-1], os.X_OK):
                missing.append("not executable: " + str(files[-1]))
            print(f"{stage}: {len(files)} expected paths, {len(missing)} missing or invalid")
            problems.extend(missing)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            problems.append(f"{stage}: {exc}")
    for entry in problems[:20]:
        print(f"Missing or invalid: {entry}", file=sys.stderr)
    if len(problems) > 20:
        print(f"... and {len(problems)-20} more", file=sys.stderr)
    if not problems:
        print("Requested checks passed.")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
