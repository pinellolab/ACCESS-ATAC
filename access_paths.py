"""Path settings shared by scripts and notebooks. Uses only the Python standard library."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent


def setting(key, default):
    raw = os.environ.get(key) or str(default)
    if any(c in raw for c in "\t\r\n"):
        raise ValueError(f"{key} contains an unsupported tab or line break")
    path = Path(raw).expanduser()
    return path if path.is_absolute() else REPO / path


ROOT = setting("ACCESS_ATAC_ROOT", REPO)
DATA = setting("ACCESS_ATAC_DATA", ROOT / "data")
RESULTS = setting("ACCESS_ATAC_RESULTS", ROOT / "results")
EXTERNAL = setting("ACCESS_ATAC_EXTERNAL", ROOT / "external")
FASTQ = setting("ACCESS_ATAC_FASTQ", DATA / "Concurrent_ACCESS_ATAC/fastq")
TSS = setting("ACCESS_ATAC_TSS", DATA / "GRCh38/hg38.refGene.TSS.bed")
MOUSE_REF = setting("ACCESS_ATAC_MOUSE_REF", DATA / "refdata-cellranger-arc-GRCm39-2024-A")
RGT_DIR = setting("RGTDATA", Path.home() / "rgtdata")
RNA_REF = setting("ACCESS_ATAC_RNA", DATA / "scRNA_mouse_airway/mouse_airway_seurat_obj.rds")
MOUSE = REPO / "04_single_cell_access_atac"
SAMPLES = setting("ACCESS_ATAC_SAMPLES", MOUSE / "samples.csv")
ALIGNMENTS = setting("ACCESS_ATAC_ALIGNMENTS", RESULTS / MOUSE.name / "01_run_nf/alignments")
CHIP_PANEL = setting("ACCESS_ATAC_PANEL", REPO / "02_tfbs_prediction/encode_peaks.tsv")
CHIP_DIR = setting("ACCESS_ATAC_CHIP_DIR", RESULTS / "02_tfbs_prediction/01_download_peaks")
NF_PIPELINE = setting("ACCESS_ATAC_NF", EXTERNAL / "nf-core-accessatacseq")
VARIANT_SCORER = setting("ACCESS_ATAC_VARIANT_SCORER", EXTERNAL / "variant-scorer")
EXTERNAL_SCORES = setting("ACCESS_ATAC_EXTERNAL_SCORES", DATA / "external_variant_scores")

if __name__ == "__main__":
    # Tab-delimited values avoid shell evaluation and allow spaces in paths.
    for name, path in list(globals().items()):
        if name.isupper() and isinstance(path, Path):
            print(name, path, sep="\t")
