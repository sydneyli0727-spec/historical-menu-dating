"""Shared Round 3 utilities. All generated files stay below experiments/round3."""
from __future__ import annotations
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score
from sklearn.svm import LinearSVC

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]


def utc():return datetime.now(timezone.utc).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1048576):h.update(block)
    return h.hexdigest()


def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def run_path(value='runs/main'):
    p=(BASE/value).resolve()
    p.relative_to(BASE)
    if p==BASE:raise ValueError('Use a child run directory')
    return p


def id_hash(ids):return hashlib.sha256('\n'.join(map(str,sorted(ids))).encode()).hexdigest()


def load_frame(run):
    manifest=read(run/'source_manifest.json')
    for name in ['data/processed/menus_model.csv.gz','outputs/models/split_assignments.csv']:
        if sha(ROOT/name)!=manifest['protected_files'][name]:raise ValueError(f'Frozen input changed: {name}')
    m=pd.read_csv(ROOT/'data/processed/menus_model.csv.gz',keep_default_na=False)
    s=pd.read_csv(run/'split_assignments.csv',keep_default_na=False)
    if not m.menu_id.is_unique or not s.menu_id.is_unique:raise ValueError('Duplicate menu ID')
    out=m.merge(s[['menu_id','split']],on='menu_id',validate='one_to_one')
    if len(out)!=len(m):raise ValueError('Unassigned menu')
    return out


def config(run):
    c=read(run/'frozen_config.json')
    if sha(run/'frozen_config.json')!=read(run/'source_manifest.json')['config_sha256']:
        raise ValueError('Frozen configuration modified')
    return c


def vectorizer(kind,c):
    spec=dict(c['word_tfidf' if kind=='word' else 'character_tfidf'])
    spec['ngram_range']=tuple(spec['ngram_range'])
    return TfidfVectorizer(**spec,dtype=np.float64)


def classifier(model_id,C,c):
    if model_id=='B0':return DummyClassifier(strategy='most_frequent')
    if model_id=='M2':return LogisticRegression(C=C,**c['logistic_regression'])
    return LinearSVC(C=C,random_state=c['seed'],**c['svm'])


def score(y,pred,labels):
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(y,pred)))


def per_class(y,pred,labels):
    p,r,f,n=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    return pd.DataFrame(dict(period=labels,precision=p,recall=r,f1=f,support=n))


def save_evaluation(folder,model_id,frame,pred,labels,extra=None):
    folder.mkdir(parents=True,exist_ok=True)
    metrics=score(frame.provisional_period,pred,labels)
    row=dict(model_id=model_id,**metrics,n=len(frame),**(extra or {}))
    per_class(frame.provisional_period,pred,labels).assign(model_id=model_id).to_csv(folder/f'{model_id}_per_class.csv',index=False)
    cm=confusion_matrix(frame.provisional_period,pred,labels=labels)
    pd.DataFrame(cm,index=pd.Index(labels,name='true_period'),columns=labels).to_csv(folder/f'{model_id}_confusion_matrix.csv')
    p=frame[['menu_id','year','provisional_period','duplicate_group','n_unique_dishes','status','location']].copy()
    p['predicted_period']=pred
    p['correct']=p.provisional_period.eq(p.predicted_period)
    p['model_id']=model_id
    p.to_csv(folder/f'{model_id}_predictions.csv',index=False)
    return row


def predict(model,frame):
    return model.predict(np.zeros((len(frame),1))) if isinstance(model,DummyClassifier) else model.predict(frame.text)


def environment():
    import psutil
    return dict(utc=utc(),python=sys.version,executable=sys.executable,platform=platform.platform(),
        cpu_logical_threads=os.cpu_count(),physical_memory_gib=psutil.virtual_memory().total/2**30,
        versions={m.__name__:m.__version__ for m in [numpy_module(),pd,scipy,sklearn,joblib]},
        gpu_used=False)


def numpy_module():return np


def normalize_location(s):
    return s.fillna('').str.normalize('NFKD').str.casefold().str.replace(r'[^\w]+',' ',regex=True).str.strip()


def known_location(s):
    # Conservative exclusion of literal unknown placeholders for proxy analysis.
    return s.str.strip().ne('') & ~s.str.contains(r'not given|unknown|unnamed|unidentified|not known|restaurant name and or location',case=False,regex=True)
