"""Offline relocation checks. No external data or scheduler is required."""
import ast
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
MOUSE = ROOT / "04_single_cell_access_atac"
TFBS = ROOT / "02_tfbs_prediction"
sys.path.insert(0, str(TFBS))
from download_peaks import read_panel, restore_bytes


class PortableInputs(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix="access test ")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("ACCESS_ATAC_", "SLURM_"))}
        self.env["ACCESS_ATAC_ROOT"] = str(self.root)
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + self.env["PATH"]

    def command(self, *args, **opts):
        return subprocess.run(args, cwd=self.root, env=self.env, text=True,
                              capture_output=True, **opts)

    def test_paths_and_sample_order(self):
        out = self.command(sys.executable, ROOT / "access_paths.py", check=True)
        values = dict(row.split("\t", 1) for row in out.stdout.splitlines())
        self.assertEqual(Path(values["DATA"]), self.root / "data")
        self.assertEqual(Path(values["RESULTS"]), self.root / "results")
        ids = self.command(sys.executable, MOUSE / "samples.py", "ids", check=True).stdout.splitlines()
        self.assertEqual(ids, [f"batch{i}_in{j}" for i in (1, 2) for j in range(1, 5)])
        if shutil.which("Rscript"):
            r = subprocess.run(["Rscript", "--vanilla", "-e",
                                'source("../config/paths.R"); cat(paths[["DATA"]])'],
                               cwd=MOUSE, env=self.env, capture_output=True, text=True, check=True)
            self.assertEqual(r.stdout, values["DATA"])

    def test_sheet(self):
        sheet = self.root / "samples.csv"
        self.env["ACCESS_ATAC_SAMPLES"] = str(sheet)
        self.env["ACCESS_ATAC_DATA"] = str(self.root)
        header = "sample,fastq_1,fastq_2,barcode\n"
        row = "unique,1.fq.gz,2.fq.gz,bc.fq.gz\n"
        sheet.write_text(header + row)
        cli = [sys.executable, MOUSE / "samples.py", "nextflow"]
        self.assertNotEqual(self.command(*cli).returncode, 0)
        for i in [1, 2]:
            (self.root / f"{i}.fq.gz").write_bytes(b"test")
        result = self.command(*cli, check=True)
        generated = list(csv.DictReader(result.stdout.splitlines()))
        self.assertEqual(generated, [dict(sample="unique", fastq_1=str(self.root / "1.fq.gz"),
                                          fastq_2=str(self.root / "2.fq.gz"))])
        sheet.write_text(header + row * 2)
        self.assertNotEqual(self.command(*cli).returncode, 0)

    def test_encode_manifest(self):
        rows = read_panel(TFBS / "encode_peaks.tsv")
        self.assertEqual(len(rows), 774)
        self.assertEqual(sum(r["cell"] == "K562" for r in rows), 237)
        self.assertEqual(len({r["file_id"] for r in rows}), len(rows))
        a, b = b"chr2\t50\t51\n", b"chr1\t245\t246\n"
        self.assertEqual(restore_bytes([a, b], "test"), b + a)

    def test_array_map(self):
        # Capture arguments only, without launching deamTools or writing to study results.
        stub = self.root / "deamtools"
        stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        stub.chmod(0o755)
        self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        for step, n in [("06", 10), ("07", 6)]:
            script = next((ROOT / "01_process_access").glob(step + "_*.sh"))
            names = set()
            for i in range(n):
                out = self.command("bash", script, str(i), check=True).stdout.splitlines()
                names.add(out[out.index("--out_name") + 1])
                self.assertIn(str(self.root / "results"), out[out.index("--out_dir") + 1])
            wanted = {f"{cell}_atac_{tag}" for cell in ["K562", "HepG2"]
                      for tag in ["ext100", "ext50", "noext"]}
            if step == "06":
                wanted.update(f"{cell}_access_{tag}" for cell in ["K562", "HepG2"]
                              for tag in ["ext50", "noext"])
            self.assertEqual(names, wanted)
            self.assertNotEqual(self.command("bash", script, str(n)).returncode, 0)

    def test_sources(self):
        r_code = []
        for p in sorted(ROOT.glob("0*/*.sh")):
            self.command("bash", "-n", p, check=True)
        for p in sorted(ROOT.glob("0*/*.ipynb")):
            nb = json.loads(p.read_text())
            language = nb["metadata"]["kernelspec"]["language"].lower()
            for c in nb["cells"]:
                if c["cell_type"] != "code":
                    continue
                source = "".join(c["source"])
                if language == "python":
                    ast.parse(source, filename=p.name)
                else:
                    r_code.append(source)
        if shutil.which("Rscript"):
            script = self.root / "notebooks.R"
            script.write_text("\n\n".join(r_code))
            self.command("Rscript", "--vanilla", "-e", "invisible(parse(file=commandArgs(TRUE)[1]))", script, check=True)


if __name__ == "__main__":
    unittest.main()
