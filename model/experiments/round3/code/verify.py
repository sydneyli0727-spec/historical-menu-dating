"""Check saved artifacts against actual inputs, predictions and model IDF."""
from __future__ import annotations
import argparse
import ast
import gc
from datetime import datetime
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import BASE,ROOT,run_path,config,load_frame,read,dump,sha,utc,id_hash,predict


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',default='runs/main');args=p.parse_args();run=run_path(args.run_dir)
    c=config(run);manifest=read(run/'source_manifest.json');selection=read(run/'selection/selected_configurations.json')
    seal=read(run/'MODEL_FREEZE.json');complete=read(run/'FINAL_EVALUATION_COMPLETE.json');lock=read(run/'FINAL_EVALUATION_LOCK.json')
    checks={}
    changed=[name for name,value in manifest['protected_files'].items() if not (ROOT/name).exists() or sha(ROOT/name)!=value]
    assert not changed,changed
    checks['protected_existing_files_unchanged']=len(manifest['protected_files'])
    times=[manifest['frozen_utc'],selection['frozen_utc'],seal['frozen_utc'],lock['started_utc'],complete['completed_utc']]
    assert [datetime.fromisoformat(x) for x in times]==sorted(datetime.fromisoformat(x) for x in times)
    checks['freeze_selection_refit_evaluation_chronology_valid']=True
    assert sha(run/'cv_folds.csv')==manifest['cv_sha256']
    assert sha(run/'split_assignments.csv')==manifest['split_sha256']
    assert sha(run/'selection/selected_configurations.json')==seal['selection_sha256']
    assert sha(run/'evaluation/model_comparison.csv')==complete['model_comparison_sha256']
    checks['frozen_configs_and_results_hashes_valid']=True
    frame=load_frame(run);dev=frame[frame.split.ne('test')];test=frame[frame.split.eq('test')]
    assert frame.groupby('duplicate_group').split.nunique().max()==1
    train=frame[frame.split.eq('train')]
    folds=pd.read_csv(run/'cv_folds.csv')
    assert set(folds.menu_id)==set(train.menu_id)
    for k in range(c['cv']['n_splits']):
        validation_ids=set(folds.loc[folds.validation_fold.eq(k),'menu_id'])
        vi=train[train.menu_id.isin(validation_ids)];ti=train[~train.menu_id.isin(validation_ids)]
        assert not set(ti.duplicate_group)&set(vi.duplicate_group)
        assert id_hash(ti.menu_id)==manifest['folds'][k]['train_id_hash']
        assert id_hash(vi.menu_id)==manifest['folds'][k]['validation_id_hash']
    cv=pd.read_csv(run/'selection/cv_fold_metrics.csv')
    assert len(cv[cv.model_id.ne('B0')])==27 and cv.converged.all()
    oof=pd.read_csv(run/'selection/cv_out_of_fold_predictions.csv.gz')
    assert oof.groupby(['model_id','C']).menu_id.nunique().eq(len(train)).all()
    assert oof.groupby(['model_id','C','menu_id']).size().eq(1).all()
    checks['cv_learning_fits']=27;checks['all_recorded_fits_converged']=True
    assert read(run/'MODEL_FREEZE.json')['final_train_id_hash']==id_hash(dev.menu_id)
    res=pd.read_csv(run/'final_training_resources.csv')
    assert res.train_id_hash.nunique()==1 and res.train_n.eq(len(dev)).all()
    comparison=pd.read_csv(run/'evaluation/model_comparison.csv').set_index('model_id')
    assert comparison.n.eq(len(test)).all() and comparison.final_train_n.eq(len(dev)).all()
    checks['all_systems_same_final_training_and_test_ids']=True
    checks['recomputed_metrics']={};checks['training_only_idf_error']={};zero_ids={}
    with threadpool_limits(limits=c['execution']['blas_threads']):
        for mid in c['models']:
            assert sha(run/f'models/{mid}.joblib')==seal['models'][mid]
            pred=pd.read_csv(run/f'evaluation/{mid}_predictions.csv')
            assert pred.menu_id.tolist()==test.menu_id.tolist()
            assert pred.provisional_period.tolist()==test.provisional_period.tolist()
            cm=np.zeros((len(c['labels']),len(c['labels'])),dtype=int)
            for a,b in zip(pred.provisional_period,pred.predicted_period):cm[c['labels'].index(a),c['labels'].index(b)]+=1
            saved=pd.read_csv(run/f'evaluation/{mid}_confusion_matrix.csv',index_col=0).to_numpy()
            assert np.array_equal(cm,saved) and cm.sum()==len(test)
            d=np.diag(cm);support=cm.sum(axis=1);denominator=support+cm.sum(axis=0)
            vals=dict(accuracy=float(d.sum()/cm.sum()),macro_f1=float(np.mean(np.divide(2*d,denominator,out=np.zeros(len(d)),where=denominator!=0))),
                      balanced_accuracy=float(np.mean(d/support)))
            for metric,v in vals.items():assert np.isclose(v,comparison.loc[mid,metric],rtol=0,atol=1e-12)
            checks['recomputed_metrics'][mid]=vals
            model=joblib.load(run/f'models/{mid}.joblib')
            indices=test.groupby('provisional_period',sort=False).head(8).index
            subset=test.loc[indices]
            new=predict(model,subset)
            old=pred.set_index('menu_id').loc[subset.menu_id,'predicted_period'].to_numpy()
            assert np.array_equal(new,old)
            if mid!='B0':
                assert model.named_steps['classifier'].C==selection['chosen_C'][mid]
                v=model.named_steps['tfidf'];x=v.transform(dev.text)
                error=float(np.max(np.abs(v.idf_-(np.log((1+len(dev))/(1+x.getnnz(axis=0)))+1))))
                assert error<1e-12;checks['training_only_idf_error'][mid]=error
                z=v.transform(test.text)
                zero_ids[mid]=test.loc[z.getnnz(axis=1)==0,'menu_id'].tolist()
                del x,z
            del model;gc.collect()
    a=joblib.load(run/'models/M1.joblib').named_steps['tfidf'];b=joblib.load(run/'models/M2.joblib').named_steps['tfidf']
    assert a.vocabulary_==b.vocabulary_ and np.array_equal(a.idf_,b.idf_)
    checks['M1_M2_identical_word_vocabulary_and_idf']=True
    checks['empty_feature_menu_ids']=zero_ids
    contribution=pd.read_csv(run/'handoff/example_feature_contributions.csv')
    assert np.allclose(contribution.full_feature_sum_plus_intercept,contribution.decision_score_contrast,rtol=1e-7,atol=1e-7)
    checks['local_linear_explanations_match_decision_contrasts']=True
    handoff=pd.read_csv(run/'handoff/metrics_long_for_presentation.csv')
    assert len(handoff)==24
    assert handoff[handoff.stage.eq('legacy_test')].train_n.eq(len(dev)).all()
    per=pd.read_csv(run/'handoff/per_class_metrics.csv')
    assert len(per)==24 and per.groupby('model_id').support.sum().eq(len(test)).all()
    flat=pd.read_csv(run/'handoff/confusion_matrices_long.csv')
    assert len(flat)==144 and flat.groupby('model_id')['count'].sum().eq(len(test)).all()
    proxy=pd.read_csv(run/'handoff/location_proxy_comparison.csv')
    assert proxy.loc[proxy.n_classes.lt(6),['macro_f1','balanced_accuracy']].isna().all().all()
    checks['handoff_metrics_and_class_coverage_valid']=True
    assert not list(run.rglob('*.png')) and not list(run.rglob('*.pptx'))
    for path in (BASE/'code').glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    checks['new_eda_or_presentation_files_created']=False
    example=dev.iloc[0]
    (run/'examples').mkdir(exist_ok=True)
    (run/'examples'/f'menu_{example.menu_id}_dishes.txt').write_text(example.text,encoding='utf-8')
    checks['real_development_menu_example']=int(example.menu_id)
    packages=['numpy','pandas','scipy','scikit-learn','joblib','psutil','threadpoolctl']
    observed='\n'.join(f'{name}=={importlib.metadata.version(name)}' for name in packages)+'\n'
    (run/'requirements-observed.txt').write_text(observed,encoding='utf-8')
    dump(run/'code_manifest.json',{p.name:sha(p) for p in (BASE/'code').glob('*.py')})
    dump(run/'verification.json',dict(verified_utc=utc(),status='passed',checks=checks,
        note='Post-evaluation integrity checks only; no training or model reselection.'))
    print('VERIFICATION PASSED',checks,flush=True)


if __name__=='__main__':main()
