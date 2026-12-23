# Rebuild the RNA reference consumed by notebook 14 from the public UMI matrix.
# This uses the normalization and labels in the original mouse airway notebooks.
suppressPackageStartupMessages(library(Seurat))
source(if (file.exists("config/paths.R")) "config/paths.R" else "../config/paths.R")
input <- file.path(paths[["DATA"]], "scRNA_mouse_airway", "GSE103354_Trachea_droplet_UMIcounts.txt")
if (!file.exists(input) && file.exists(paste0(input, ".gz"))) input <- paste0(input, ".gz")
if (!file.exists(input)) stop("Missing GSE103354 mouse trachea UMI matrix. See INSTALLATION.md.")
dest <- paths[["RNA_REF"]]
if (file.exists(dest)) stop("RNA reference already exists at ", dest)
dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
counts <- read.table(input, header = TRUE, row.names = 1)
obj <- CreateSeuratObject(counts = counts, project = "MouseAirway", min.cells = 1, min.features = 1)
labels <- stringr::str_split_fixed(colnames(obj), pattern = "_", n = 3)[, 3]
labels <- gsub("Neuroendocrine", "PNEC", labels)
obj$cell_type <- factor(labels, levels = c("Basal", "Club", "Ciliated", "Goblet", "PNEC", "Ionocyte", "Tuft"))
if (anyNA(obj$cell_type)) stop("Unrecognized cell labels in the input matrix.")
obj[["percent.mt"]] <- PercentageFeatureSet(obj, pattern = "^mt-")
obj <- NormalizeData(obj)
obj <- FindVariableFeatures(obj, selection.method = "vst", nfeatures = 2000)
obj <- ScaleData(obj)
obj <- RunPCA(obj, verbose = FALSE)
obj <- RunUMAP(obj, dims = 1:30)
obj <- RunTSNE(obj, dims = 1:30)
Idents(obj) <- obj$cell_type
saveRDS(obj, dest)
