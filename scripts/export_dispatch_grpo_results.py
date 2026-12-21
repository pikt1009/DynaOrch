"""Export this GRPO run only; no datasets, unrelated checkpoints or credentials."""
import argparse
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", required=True)
args = parser.parse_args()
root = Path(args.run_dir).resolve()
required = ["summary.json", "training_report.json", "best.pt", "warmstart.pt",
    "selected_fit.parquet", "warmstart_fit.parquet", "frozen_fit_recheck/summary.json"]
if any(not (root / name).is_file() for name in required):
    raise SystemExit("Incomplete run: required GRPO evidence is missing")
archive = root.parent / (root.name + "_diagnostic.zip")
with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as output:
    for name in required + ["progress.json", "raw_proposal_last.pt", "frozen_fit_recheck.log"]:
        path = root / name
        if path.is_file():
            output.write(path, root.name + "/" + name)
print("Diagnostic archive:", archive)
