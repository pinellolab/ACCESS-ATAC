# Figure 2i (workflow) and 2j (one paired AUROC per ENCODE peak file).
suppressPackageStartupMessages({
    library(ggplot2)
    library(cowplot)
    library(grid)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
if (length(script)) setwd(dirname(dirname(normalizePath(script[1]))))
source("config/paths.R")
base <- file.path(paths[["RESULTS"]], "02_tfbs_prediction")
out <- file.path(base, "10_plot_footprint_summary")
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- read.csv(file.path(base, "09_evaluate_footprint_auroc", "paired_auroc.csv"))
panel <- read.delim(paths[["CHIP_PANEL"]])
stopifnot(nrow(d) == 774L, !anyDuplicated(d$file_id),
          sum(d$cell == "K562") == 237L, sum(d$cell == "HepG2") == 537L,
          setequal(paste(d$cell, d$file_id), paste(panel$cell, panel$file_id)),
          !anyNA(d), all(d$npos > 0 & d$nneg > 0),
          all(abs(d$delta_auroc - (d$access_auroc - d$atac_auroc)) < 1e-10))
d$cell <- factor(d$cell, levels = c("HepG2", "K562"))

# The manuscript schematic was assembled in Illustrator. Redraw the same workflow.
box_label <- function(x, y, width, label) {
    grid.rect(x, y, width, .112, gp = gpar(fill = "white", col = "black", lwd = .9))
    grid.text(label, x, y, gp = gpar(fontsize = 9, fontfamily = "Helvetica"))
}
connector <- function(x1, y1, x2, y2) {
    grid.lines(c(x1, x2), c(y1, y2), gp = gpar(lwd = .85, fill = "black"),
               arrow = arrow(type = "closed", length = unit(1.6, "mm")))
}

# Keep the published scale on the original data and expand it if necessary.
limits <- range(c(.55, .90, d$atac_auroc, d$access_auroc))
p <- ggplot(d, aes(x = atac_auroc, y = access_auroc)) +
    geom_point(aes(color = cell), shape = 1, size = 2, alpha = .6) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
    scale_color_manual(values = c(HepG2 = "#F8766D", K562 = "#00BFC4")) +
    theme_cowplot() +
    labs(x = "ATAC", y = "ACCESS", color = NULL) +
    coord_cartesian(xlim = limits, ylim = limits) +
    theme(legend.title = element_blank(), legend.position = "inside",
          legend.position.inside = c(.7, .1))
stopifnot(nrow(ggplot_build(p)$data[[1]]) == 774L)
ggsave(file.path(out, "tobias_auroc_plot.pdf"), plot = p, width = 4, height = 4)
