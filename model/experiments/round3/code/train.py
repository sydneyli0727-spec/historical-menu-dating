"""CV + validation selection, then refit frozen systems. Never evaluates test."""
from __future__ import annotations
import argparse
import gc
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits,threadpool_info
from common import (BASE,run_path,config,load_frame,read,dump,sha,utc,id_hash,
                    vectorizer,classifier,score,save_evaluation)


def fit_checked(estimator,X,y):
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        estimator.fit(X,y)
    return dict(fit_seconds=time.perf_counter()-start,
        converged=not any(issubclass(w.category,ConvergenceWarning) for w in messages),
        warnings=[str(w.message) for w in messages])


def feature_fit(kind,c,training,validation):
    start=time.perf_counter();v=vectorizer(kind,c)
    xt=v.fit_transform(training.text);xv=v.transform(validation.text)
    assert hasattr(xt,'tocsr') and hasattr(xv,'tocsr')
    expected=np.log((1+len(training))/(1+xt.getnnz(axis=0)))+1
    error=float(np.max(np.abs(expected-v.idf_)))
    assert error<1e-12
    audit=dict(representation=kind,train_n=len(training),validation_n=len(validation),
        train_id_hash=id_hash(training.menu_id),validation_id_hash=id_hash(validation.menu_id),
        vocabulary_size=len(v.vocabulary_),max_idf_training_only_error=error,
        train_nonzero_values=int(xt.nnz),validation_nonzero_values=int(xv.nnz),
        empty_validation_documents=int((xv.getnnz(axis=1)==0).sum()),
        feature_fit_transform_seconds=time.perf_counter()-start,
        process_rss_mib=psutil.Process().memory_info().rss/2**20)
    return v,xt,xv,audit


def select(run,c,frame):
    folder=run/'selection'
    if folder.exists():raise FileExistsError('Selection directory exists: use a new run directory to reproduce')
    folder.mkdir()
    train=frame[frame.split.eq('train')].copy()
    val=frame[frame.split.eq('validation')].copy()
    foldmap=pd.read_csv(run/'cv_folds.csv').set_index('menu_id').validation_fold
    assigned=train.menu_id.map(foldmap)
    assert assigned.notna().all()
    rows,features,oof=[],[],[]
    progress=folder/'progress.jsonl'
    for fold in range(c['cv']['n_splits']):
        ti=train[assigned.ne(fold)];vi=train[assigned.eq(fold)]
        assert not set(ti.duplicate_group) & set(vi.duplicate_group)
        for kind,systems in [('word',['M1','M2']),('character',['M3'])]:
            v,xt,xv,audit=feature_fit(kind,c,ti,vi)
            features.append(dict(stage='cv',fold=fold,**audit))
            print(f'CV fold {fold} {kind}: {xt.shape}, {xt.nnz:,} nonzeros',flush=True)
            for mid in systems:
                for C in c['C_candidates']:
                    clf=classifier(mid,C,c);status=fit_checked(clf,xt,ti.provisional_period)
                    start=time.perf_counter();pred=clf.predict(xv);seconds=time.perf_counter()-start
                    row=dict(model_id=mid,C=C,fold=fold,representation=kind,**score(vi.provisional_period,pred,c['labels']),
                        **status,predict_seconds=seconds,train_n=len(ti),validation_n=len(vi),feature_count=xt.shape[1])
                    rows.append(row)
                    with progress.open('a',encoding='utf-8') as out:out.write(__import__('json').dumps(row)+'\n')
                    p=vi[['menu_id','provisional_period']].copy();p['prediction']=pred;p['fold']=fold;p['model_id']=mid;p['C']=C;oof.append(p)
                    print(f"  {mid} C={C}: Macro-F1={row['macro_f1']:.4f}, fit={row['fit_seconds']:.2f}s, converged={row['converged']}",flush=True)
                    del clf
            del v,xt,xv;gc.collect()
        dummy=classifier('B0',None,c);dummy.fit(np.zeros((len(ti),1)),ti.provisional_period)
        pred=dummy.predict(np.zeros((len(vi),1)))
        rows.append(dict(model_id='B0',C=0,fold=fold,representation='none',**score(vi.provisional_period,pred,c['labels']),
                         converged=True,fit_seconds=0,train_n=len(ti),validation_n=len(vi),feature_count=0))
    cv=pd.DataFrame(rows)
    cv.to_csv(folder/'cv_fold_metrics.csv',index=False)
    pd.concat(oof,ignore_index=True).to_csv(folder/'cv_out_of_fold_predictions.csv.gz',index=False)
    summary=cv.groupby(['model_id','C'],sort=False).agg(mean_macro_f1=('macro_f1','mean'),sd_macro_f1=('macro_f1','std'),
        mean_accuracy=('accuracy','mean'),mean_balanced_accuracy=('balanced_accuracy','mean'),
        total_classifier_fit_seconds=('fit_seconds','sum'),all_converged=('converged','all')).reset_index()
    summary.to_csv(folder/'cv_summary.csv',index=False)
    chosen={}
    for mid in ['M1','M2','M3']:
        candidates=summary[summary.model_id.eq(mid) & summary.all_converged]
        if len(candidates)==0:raise RuntimeError(f'No converged CV candidates for {mid}; evaluation remains locked')
        best=candidates.sort_values(['mean_macro_f1','C'],ascending=[False,True]).iloc[0]
        chosen[mid]=float(best.C)
    validation_rows=[]
    dummy=classifier('B0',None,c);dummy.fit(np.zeros((len(train),1)),train.provisional_period)
    pred=dummy.predict(np.zeros((len(val),1)))
    validation_rows.append(save_evaluation(folder/'validation','B0',val,pred,c['labels'],dict(C=0,train_n=len(train),feature_count=0)))
    models=folder/'validation_models';models.mkdir()
    joblib.dump(dummy,models/'B0.joblib',compress=3)
    for kind,systems in [('word',['M1','M2']),('character',['M3'])]:
        v,xt,xv,audit=feature_fit(kind,c,train,val)
        features.append(dict(stage='validation',fold=-1,**audit))
        for mid in systems:
            clf=classifier(mid,chosen[mid],c);status=fit_checked(clf,xt,train.provisional_period)
            if not status['converged']:raise RuntimeError(f'Validation fit did not converge: {mid}')
            pred=clf.predict(xv)
            validation_rows.append(save_evaluation(folder/'validation',mid,val,pred,c['labels'],
                dict(C=chosen[mid],train_n=len(train),feature_count=xt.shape[1],**status)))
            joblib.dump(Pipeline([('tfidf',v),('classifier',clf)]),models/f'{mid}.joblib',compress=3)
            print(f"VALIDATION {mid} C={chosen[mid]}: {validation_rows[-1]['macro_f1']:.4f}",flush=True)
        del v,xt,xv;gc.collect()
    pd.DataFrame(features).to_csv(folder/'feature_fit_audit.csv',index=False)
    validation=pd.DataFrame(validation_rows);validation.to_csv(folder/'validation_comparison.csv',index=False)
    winner=validation[validation.model_id.ne('B0')].sort_values(['macro_f1','model_id'],ascending=[False,True]).iloc[0].model_id
    selection=dict(frozen_utc=utc(),source_config_sha256=sha(run/'frozen_config.json'),
        chosen_C=chosen,preselected_system=winner,selection_rule=c['selection'],
        cv_summary_sha256=sha(folder/'cv_summary.csv'),validation_comparison_sha256=sha(folder/'validation_comparison.csv'),
        model_selection_used_test=False,learning_cv_fit_count=27,
        train_id_hash=id_hash(train.menu_id),validation_id_hash=id_hash(val.menu_id),
        selection_code_sha256={p.name:sha(p) for p in (BASE/'code').glob('*.py')})
    dump(folder/'selected_configurations.json',selection)
    print('SELECTION FROZEN',selection,flush=True)


def refit(run,c,frame):
    selection=read(run/'selection/selected_configurations.json')
    folder=run/'models'
    if folder.exists():raise FileExistsError('Models already exist; refusing overwrite')
    folder.mkdir()
    dev=frame[frame.split.ne('test')].copy()
    info=[]
    dummy=classifier('B0',None,c);start=time.perf_counter();dummy.fit(np.zeros((len(dev),1)),dev.provisional_period)
    joblib.dump(dummy,folder/'B0.joblib',compress=3)
    info.append(dict(model_id='B0',train_n=len(dev),feature_count=0,C=0,classifier_fit_seconds=time.perf_counter()-start,
                     train_id_hash=id_hash(dev.menu_id),warnings=[],converged=True))
    for kind,systems in [('word',['M1','M2']),('character',['M3'])]:
        start=time.perf_counter();v=vectorizer(kind,c);x=v.fit_transform(dev.text)
        feature_seconds=time.perf_counter()-start
        assert hasattr(x,'tocsr')
        expected=np.log((1+len(dev))/(1+x.getnnz(axis=0)))+1
        error=float(np.max(np.abs(expected-v.idf_)));assert error<1e-12
        # Same matrix and fitted vocabulary/IDF object for M1 and M2.
        for mid in systems:
            clf=classifier(mid,selection['chosen_C'][mid],c)
            status=fit_checked(clf,x,dev.provisional_period)
            if not status['converged']:raise RuntimeError(f'Final fit not converged: {mid}')
            joblib.dump(Pipeline([('tfidf',v),('classifier',clf)]),folder/f'{mid}.joblib',compress=3)
            info.append(dict(model_id=mid,train_n=len(dev),train_id_hash=id_hash(dev.menu_id),
                representation=kind,C=selection['chosen_C'][mid],feature_count=x.shape[1],
                feature_fit_seconds=feature_seconds,max_idf_training_only_error=error,
                classifier_fit_seconds=status.pop('fit_seconds'),process_rss_mib=psutil.Process().memory_info().rss/2**20,**status))
            print(f'REFIT {mid}: {len(dev)} menus, {x.shape[1]} features',flush=True)
        del v,x;gc.collect()
    pd.DataFrame(info).to_csv(run/'final_training_resources.csv',index=False)
    dump(run/'MODEL_FREEZE.json',dict(frozen_utc=utc(),selection_sha256=sha(run/'selection/selected_configurations.json'),
        models={mid:sha(folder/f'{mid}.joblib') for mid in c['models']},final_train_id_hash=id_hash(dev.menu_id),
        final_train_n=len(dev),all_systems_same_training_ids=True,test_evaluated=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',default='runs/main');parser.add_argument('--phase',choices=['select','refit'],required=True)
    args=parser.parse_args();run=run_path(args.run_dir);c=config(run)
    if (run/'FINAL_EVALUATION_LOCK.json').exists():raise RuntimeError('Test evaluation already started; no training changes permitted in this run')
    frame=load_frame(run)
    # Training phases remove test rows before any feature extraction or selection.
    frame=frame[frame.split.ne('test')].copy()
    with threadpool_limits(limits=c['execution']['blas_threads']):
        dump(run/f'threadpools_{args.phase}.json',threadpool_info())
        (select if args.phase=='select' else refit)(run,c,frame)


if __name__=='__main__':main()
