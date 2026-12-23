"""Figure 2k. Export one ROC panel per published example."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc

from footprint_io import CELLS, EVALUATION, EXAMPLES, OUT

COLORS = {"ACCESS": "#6a51a3", "ATAC": "#238b45"}


def main():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
        }
    )
    output = OUT / "11_plot_footprint_roc"
    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(EVALUATION / "paired_auroc.csv", float_precision="round_trip").set_index(
        ["cell", "file_id"], verify_integrity=True
    )
    for cell in CELLS:
        example = EXAMPLES[cell]
        accession = example["peak_id"]
        scores = metrics.loc[(cell, accession)]
        table = pd.read_csv(EVALUATION / f"{cell}_{accession}_roc.csv", float_precision="round_trip")
        if not (table.cell.eq(cell) & table.file_id.eq(accession)).all():
            raise ValueError(f"Inconsistent ROC file for {cell} {accession}")
        fig, ax = plt.subplots(figsize=(2.5, 2.5))
        ax.set_title(f"{cell} ({example['tf']})", fontsize=10, pad=6)
        for assay, color in COLORS.items():
            sub = table[table.method.eq(assay)].sort_values("point")
            area = scores[assay.lower() + "_auroc"]
            np.testing.assert_allclose(auc(sub.fpr, sub.tpr), area, rtol=0, atol=1e-10)
            ax.plot(sub.fpr, sub.tpr, color=color, lw=1.4, label=f"{assay} ({area:.2f})")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate")
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"{x:.1f}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, pos: f"{y:.1f}"))
        ax.legend(frameon=True, fontsize=8, loc="lower right")
        pdf = output / f"tobias_roc_{cell}_{accession}.pdf"
        fig.savefig(pdf, dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print(pdf)


if __name__ == "__main__":
    main()
