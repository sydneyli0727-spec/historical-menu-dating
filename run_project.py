"""Top-level command line interface. All paths are relative to this distribution."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "model/experiments/round3/code"
RUN = CODE.parent / "runs/main"


def run(path,*args):
    subprocess.run([sys.executable, "-B",str(path),*map(str,args)],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="task",required=True)
    for name in ["prepare","figures","check"]:
        sub.add_parser(name)
    pred=sub.add_parser("predict")
    pred.add_argument("file", nargs="?",type=Path,default=RUN/"examples/menu_12463_dishes.txt")
    pred.add_argument("--model",choices=["B0","M1","M2","M3"])
    train=sub.add_parser("train")
    train.add_argument("--run-dir",required=True,help="New directory under model/experiments/round3, e.g. runs/replay_01")
    a=parser.parse_args()
    if a.task=="prepare":
        for name in ["rebuild_menu_dataset","rebuild_grouped_split"]:
            run(ROOT/f"data_preparation/{name}.py")
    elif a.task=="figures":
        for name in ["build_eda_and_model_figures","build_report_figures"]:
            run(ROOT/f"visualization/{name}.py")
    elif a.task=="predict":
        run(CODE/"predict.py",a.file.resolve(),*(["--model",a.model] if a.model else []))
    elif a.task=="train":
        run(CODE/"run_all.py","--run-dir",a.run_dir)
    else:
        run(ROOT/"verify_submission.py")


if __name__=="__main__":
    main()
