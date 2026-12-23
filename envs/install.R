# Run in the dedicated R 4.4 environment from the checkout root.
options(repos = c(CRAN = "https://cloud.r-project.org"), timeout = 1200)
stopifnot(getRversion() >= "4.4", getRversion() < "4.5")
BiocManager::install(version = "3.20", ask = FALSE, update = FALSE)
options(repos = BiocManager::repositories())
install_version <- function(name, version) {
    if (!name %in% rownames(installed.packages()) || as.character(packageVersion(name)) != version) {
        remotes::install_version(name, version = version, upgrade = "never",
                                 dependencies = NA, repos = getOption("repos")["CRAN"])
    }
}
# Keep the Seurat 5 and ggplot2 3 APIs used by the archived analysis.
pinned <- c(ggplot2 = "3.5.2", patchwork = "1.3.1", cowplot = "1.1.3",
            SeuratObject = "5.1.0", Seurat = "5.4.0")
BiocManager::install(c("GenomicRanges", "IRanges", "S4Vectors", "rtracklayer", "Gviz",
                       "Rsamtools", "BSgenome.Mmusculus.UCSC.mm39", "ComplexHeatmap",
                       "chromVAR", "motifmatchr", "rhdf5", "sparseMatrixStats"),
                     ask = FALSE, update = FALSE)
for (name in names(pinned)) install_version(name, pinned[[name]])
install_version("Signac", "1.16.0")
BiocManager::install(c("dplyr", "future", "glue", "magrittr", "openxlsx", "pheatmap",
                       "stringr", "tibble", "tidyr", "ComplexUpset", "hexbin", "Rtsne",
                       "harmony", "nabor"), ask = FALSE, update = FALSE)
for (repo in c("GreenleafLab/chromVARmotifs", "immunogenomics/presto",
               "GreenleafLab/ArchR@v1.0.3")) {
    remotes::install_github(repo, dependencies = NA, upgrade = "never")
}
needed <- c(names(pinned), "ArchR", "Signac", "Gviz", "ComplexHeatmap", "rtracklayer",
            "BSgenome.Mmusculus.UCSC.mm39", "openxlsx", "ComplexUpset", "pheatmap",
            "tibble", "tidyr", "stringr", "dplyr", "glue", "future", "IRkernel")
stopifnot(all(vapply(needed, requireNamespace, logical(1), quietly = TRUE)))
print(vapply(needed, function(pkg) as.character(packageVersion(pkg)), character(1)))
IRkernel::installspec(user = TRUE, name = "access-r", displayname = "R (ACCESS-ATAC)")
