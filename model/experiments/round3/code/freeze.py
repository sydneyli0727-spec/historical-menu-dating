"""Freeze actual splits, CV folds, source hashes and protocol before training."""
import argparse
import shutil
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from common import BASE,ROOT,run_path,read,dump,sha,utc,id_hash,environment


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',default='runs/main');args=parser.parse_args()
    run=run_path(args.run_dir)
    if run.exists():raise FileExistsError(f'Refusing overwrite: {run}')
    run.mkdir(parents=True)
    protected={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in ROOT.rglob('*')
        if p.is_file() and not p.is_relative_to(BASE) and '.git' not in p.parts and '__pycache__' not in p.parts}
    c=read(BASE/'protocol.json')
    dump(run/'frozen_config.json',c)
    shutil.copyfile(ROOT/c['source_split'],run/'split_assignments.csv')
    m=pd.read_csv(ROOT/c['source_dataset'],keep_default_na=False)
    s=pd.read_csv(run/'split_assignments.csv',keep_default_na=False)
    assert m.menu_id.is_unique and s.menu_id.is_unique and len(m)==len(s)
    f=m.merge(s[['menu_id','split']],on='menu_id',validate='one_to_one')
    assert len(f)==16940
    assert not f.text.str.contains(r'\d',regex=True).any()
    assert f.groupby('duplicate_group').split.nunique().max()==1
    assert f.groupby('text_sha256').split.nunique().max()==1
    for label,bounds in zip(c['labels'],c['periods']):
        assert f.loc[f.provisional_period.eq(label),'year'].between(*bounds).all()
    assert set(f.provisional_period)==set(c['labels'])
    pages=pd.read_csv(ROOT/'data/raw/MenuPage.csv',usecols=['menu_id','image_id','uuid'],keep_default_na=False).merge(s[['menu_id','split']],on='menu_id')
    page_checks={k:int(pages.groupby(k).split.nunique().gt(1).sum()) for k in ['image_id','uuid']}
    assert not any(page_checks.values())
    edges=pd.read_csv(ROOT/'data/audit/duplicate_group_edges.csv')
    smap=s.set_index('menu_id').split;a,b=edges.menu_id_a.map(smap),edges.menu_id_b.map(smap)
    assert not (a.notna() & b.notna() & a.ne(b)).any()
    train=f[f.split.eq('train')].reset_index(drop=True)
    cv=StratifiedGroupKFold(n_splits=c['cv']['n_splits'],shuffle=True,random_state=c['seed'])
    assignment=pd.DataFrame({'menu_id':train.menu_id,'validation_fold':-1})
    folds=[]
    for k,(ti,vi) in enumerate(cv.split(train.text,train.provisional_period,train.duplicate_group)):
        assignment.loc[vi,'validation_fold']=k
        assert not set(train.duplicate_group.iloc[ti]) & set(train.duplicate_group.iloc[vi])
        assert set(train.provisional_period.iloc[vi])==set(c['labels'])
        folds.append(dict(fold=k,train_n=len(ti),validation_n=len(vi),train_id_hash=id_hash(train.menu_id.iloc[ti]),validation_id_hash=id_hash(train.menu_id.iloc[vi])))
    assert assignment.validation_fold.ge(0).all()
    assignment.to_csv(run/'cv_folds.csv',index=False)
    counts=pd.crosstab(f.provisional_period,f.split).reindex(c['labels'])
    counts.to_csv(run/'split_class_counts.csv')
    dump(run/'source_manifest.json',dict(frozen_utc=utc(),protected_files=protected,config_sha256=sha(run/'frozen_config.json'),
        split_sha256=sha(run/'split_assignments.csv'),cv_sha256=sha(run/'cv_folds.csv'),folds=folds,
        page_leakage_checks=page_checks,split_sample_counts=s.split.value_counts().to_dict(),
        code_sha256={p.name:sha(p) for p in (BASE/'code').glob('*.py')}))
    dump(run/'environment.json',environment())
    print('FROZEN',run,counts.to_dict(),flush=True)


if __name__=='__main__':main()
