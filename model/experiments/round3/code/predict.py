"""Predict a provisional historical period with a saved Round 3 model."""
import argparse
import html
import unicodedata
from pathlib import Path
import re
import joblib
import numpy as np
from common import run_path,read


def clean_new_names(raw):
    names=set()
    for line in raw.splitlines():
        text=html.unescape(unicodedata.normalize('NFKC',line)).casefold()
        text=''.join(x for x in unicodedata.normalize('NFKD',text) if not unicodedata.combining(x))
        name=' '.join(re.findall(r'[^\W\d_]+',text))
        if name:names.add(name)
    if not names:raise ValueError('Input contains no usable dish names')
    return '\n'.join(sorted(names))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dish_names_file',type=Path,help='UTF-8; one dish name per line')
    p.add_argument('--model',choices=['B0','M1','M2','M3'])
    p.add_argument('--run-dir',default='runs/main')
    args=p.parse_args();run=run_path(args.run_dir)
    mid=args.model or read(run/'selection/selected_configurations.json')['preselected_system']
    model=joblib.load(run/f'models/{mid}.joblib');text=clean_new_names(args.dish_names_file.read_text(encoding='utf-8'))
    pred=model.predict(np.zeros((1,1)) if mid=='B0' else [text])[0]
    import json
    print(json.dumps(dict(model_id=mid,predicted_period=pred,n_unique_dishes=len(text.splitlines()),
                         note='Six-period exploratory NYPL model. No calibrated confidence.'),ensure_ascii=False))


if __name__=='__main__':main()
