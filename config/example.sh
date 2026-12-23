# Optional overrides. Copy to config/local.sh, customize, then source it BEFORE
# submitting jobs or starting Jupyter. All settings default to the checkout.
# Paths beginning with ./ are resolved from the checkout. Use absolute paths for external files.
# export ACCESS_ATAC_ROOT="$HOME/ACCESS-study"
# export ACCESS_ATAC_DATA="$HOME/ACCESS-study/data"
# export ACCESS_ATAC_RESULTS="$HOME/ACCESS-study/results"
# export ACCESS_ATAC_EXTERNAL="$HOME/ACCESS-study/external"
# export ACCESS_ATAC_FASTQ="$HOME/data/deduplicated"
# export ACCESS_ATAC_TSS="$HOME/data/hg38.refGene.TSS.bed"
# export ACCESS_ATAC_MOUSE_REF="$HOME/references/refdata-cellranger-arc-GRCm39-2024-A"
# export ACCESS_ATAC_SAMPLES="$HOME/ACCESS-study/mouse.csv"
# export ACCESS_ATAC_ALIGNMENTS="$HOME/ACCESS-study/prealigned"
# export ACCESS_ATAC_RNA="$HOME/references/mouse_airway_seurat_obj.rds"
# export ACCESS_ATAC_NF="$HOME/code/nf-core-accessatacseq"
# export ACCESS_ATAC_PROFILE=singularity
# export ACCESS_ATAC_VARIANT_SCORER="$HOME/code/variant-scorer"
# export ACCESS_ATAC_PANEL="$HOME/ACCESS-study/encode_peaks.tsv"
# export ACCESS_ATAC_CHIP_DIR="$HOME/ACCESS-study/sorted_peaks"
# export ACCESS_ATAC_EXTERNAL_SCORES="$HOME/ACCESS-study/external_variant_scores"
# export ACCESS_ATAC_MACS2="$(conda run -n macs2 which macs2)"
# export RGTDATA="$HOME/rgtdata"
# export ACCESS_ATAC_THREADS=4
# export ACCESS_ATAC_JOBS=1
# export ACCESS_ATAC_CUDA=0   # -1 selects CPU in pipeline 02
