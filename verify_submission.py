"""Read-only integrity and score checks for the packaged project, without refitting."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
R3 = MODEL / "experiments/round3"
RUN = R3 / "runs/main"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    with (ROOT/"FILE_INDEX.csv").open(encoding="utf-8-sig", newline="") as f:
        entries=list(csv.DictReader(f))
    for entry in entries:
        assert digest(ROOT/entry["path"]) == entry["sha256"], entry["path"]
    for p in ROOT.rglob("*.py"):
        if p.relative_to(ROOT).parts[0] in {"model","data_preparation","visualization"} or p.parent == ROOT:
            ast.parse(p.read_text(encoding="utf-8-sig"))
    manifest=json.loads((RUN/"code_manifest.json").read_text())
    assert all(digest(R3/"code"/n)==h for n,h in manifest.items())
    seal=json.loads((RUN/"MODEL_FREEZE.json").read_text())
    split=pd.read_csv(MODEL/"outputs/models/split_assignments.csv")
    assert split.menu_id.is_unique and split.groupby("duplicate_group").split.nunique().max()==1
    ids=set(split.loc[split.split.eq("test"),"menu_id"])
    ref=pd.read_csv(RUN/"handoff/model_comparison_test.csv").set_index("model_id")
    for mid in ["B0","M1","M2","M3"]:
        assert digest(RUN/f"models/{mid}.joblib")==seal["models"][mid]
        pred=pd.read_csv(RUN/f"evaluation/{mid}_predictions.csv")
        assert pred.menu_id.is_unique and set(pred.menu_id)==ids
        y,p=pred.provisional_period,pred.predicted_period
        scores=[accuracy_score(y,p),f1_score(y,p,average="macro"),balanced_accuracy_score(y,p)]
        np.testing.assert_allclose(scores,ref.loc[mid,["accuracy","macro_f1","balanced_accuracy"]].astype(float),rtol=0,atol=1e-12)
    print(f"PASS: {len(entries)} indexed files, 8 original Round 3 scripts, 4 model hashes, "
          f"and 12 test scores recomputed on {len(ids):,} menus.")


if __name__=="__main__":
    main()
