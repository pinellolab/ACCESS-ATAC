Scripts to get  non-peak regions gc-matched with a given foreground (or peak) set.

### Usage

```bash 
chmod +x make_gc_matched_negatives.sh
./make_gc_matched_negatives.sh [foreground_bed] [exclude_bed] [inputlen] [output_dir] [genome] [genomewide_gc] [fold] [chrom_sizes]
```

The above script runs two python scripts `get_gc_content.py` (also called with the command `chrombpnet_gc_content_foreground`) and `get_gc_matched_negatives.py` (also called with the command `chrombpnet_gc_matched_negatives`) and a `bedtools` operation. Briefly `get_gc_content.py` finds the gc content distribution of the given foreground regions. This script filters the foreground regions if `inputlen` region cannot be formed (if the percentage of peaks filtered is high consider reducing the `inputlen` as your genome might be small). The bedtools operation keeps only those genomewide bins that do not fall in exclude bed as candidate negatives for gc-matching. `get_gc_matched_negatives.py`  filters the candidate negatives list to as many negative regions as foreround regions such that they are gc-mactched with foreground.

### Input format:

- foreground_bed: Must be a narrowPeak files, and must have 10 columns, with values minimally for chr, start, end and summit (10th column). Every region is centered at start + summit internally, across all files. For all these regions we will find the gc-content fraction and will sample negatives that match this distribution.
- exclude_bed: Must be in bed format, with values minimally for chr, start and end. These are the regions that we do not want in our negatives e.g. blacklist regions, peak regions for ATAC/DNASE bias model training etc.
- inputlen: The input length to consider for foreground gc-fraction calculation.
- output_dir: Directory to store the output files. Make sure the directory already exists. The code generates three output files described below in output format section.
- genome: Reference geneome fasta.
- Generate genome-wide GC bins from your own FASTA with the bundled `chrombpnet prep nonpeaks` command. See the main pipeline step 03.
- fold: A json file containing a dictionary with test,valid and train keys and values with corresponding chromosomes.
- chrom_sizes: TSV file with chromosome name in first column and size in the second column.

### Output format:

The script outs the following three tab seperated files - 

- foreground.gc.bed: This file has 4 columns, chr, start, end and gc fraction of the foreground bed regions centered at the summit. The start to end span a region of `inputlen`.
- candidate.negatives.bed: This file has only candidate negatives (i.e genome wide negatvies after filtering for the exlude set). It has 4 coloumns chr, start, end and gc fraction. The start to end span a region of `inputlen`. 
- negatives.bed: The final negatives with 4 columns with chr, start, end  and gc fractions of the negatives sampled. The start to end span a region of `inputlen`.
