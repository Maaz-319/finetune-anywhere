"""Re-score a downloaded D-mix evidence folder with the scoring cell from train_dmix.ipynb.

Usage: python motifforge/rescore_evidence.py <evidence-dir> <output-dir>
The evidence dir is the unzipped motifforge-evidence.zip. No GPU needed; it reuses the saved outputs.
"""

import json
import statistics  # noqa: F401  (used by the scoring cell)
import sys
from pathlib import Path

ev, OUTPUT = Path(sys.argv[1]), Path(sys.argv[2])
notebook = json.loads(Path(__file__).with_name("train_dmix.ipynb").read_text())
scoring = next("".join(c["source"]) for c in notebook["cells"]
               if c["cell_type"] == "code" and "def color_match" in "".join(c["source"]))
base_all = json.loads((ev / "base_outputs.json").read_text())
tuned_all = json.loads((ev / "tuned_outputs.json").read_text())
eval_sets, base_outputs, tuned_outputs = {}, {}, {}
for name in base_all:
    comp = json.loads((ev / "evaluation" / name / "comparison.json").read_text())
    eval_sets[name] = [{k: r[k] for k in ("id", "prompt", "messages", "reference_svg")} for r in comp]
    base_outputs[name], tuned_outputs[name] = base_all[name], tuned_all[name]
exec(scoring)
