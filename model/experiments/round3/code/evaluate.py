"""One final evaluation after model freeze. No training or parameter selection."""
from __future__ import annotations
import argparse
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import (run_path,config,load_frame,read,dump,sha,utc,save_evaluation,
                    normalize_location,known_location,score)


def feature_analysis(model_id,model,dev,test,Xtest,pred,folder,labels):
    v=model.named_steps['tfidf'];clf=model.named_steps['classifier']
    names=v.get_feature_names_out();xd=v.transform(dev.text)
    classes=list(clf.classes_);y=dev.provisional_period.to_numpy()
    top=[]
    for k,label in enumerate(classes):
        indices=np.argsort(clf.coef_[k])[-30:][::-1]
        overall=xd[:,indices].getnnz(axis=0)
        within=xd[y==label][:,indices].getnnz(axis=0)
        for rank,(j,n,nc) in enumerate(zip(indices,overall,within),1):
            top.append(dict(model_id=model_id,period=label,rank=rank,feature=names[j],feature_repr=repr(names[j]),
                coefficient=float(clf.coef_[k,j]),train_documents_with_feature=int(n),
                class_train_documents_with_feature=int(nc),class_train_documents=int((y==label).sum()),
                class_prevalence=float(nc/(y==label).sum())))
    pd.DataFrame(top).to_csv(folder/f'{model_id}_top_features.csv',index=False)
    del xd
    # Contrasts decompose predicted-vs-true/runner-up decision score differences.
    decisions=clf.decision_function(Xtest)
    examples=[]
    for label in labels:
        for correct in [True,False]:
            candidates=np.where((test.provisional_period.to_numpy()==label) & ((pred==test.provisional_period.to_numpy())==correct))[0]
            if len(candidates):examples.append(int(candidates[0]))
    contributions=[]
    for i in examples:
        p=classes.index(pred[i]);actual=classes.index(test.provisional_period.iloc[i])
        alternative=actual if p!=actual else int(np.argsort(decisions[i])[-2])
        row=Xtest.getrow(i);weights=clf.coef_[p,row.indices]-clf.coef_[alternative,row.indices]
        effects=row.data*weights
        bias=float(clf.intercept_[p]-clf.intercept_[alternative])
        total=float(effects.sum()+bias)
        expected=float(decisions[i,p]-decisions[i,alternative])
        assert np.isclose(total,expected,rtol=1e-7,atol=1e-7)
        order=np.argsort(np.abs(effects))[-12:][::-1]
        for rank,j in enumerate(order,1):
            contributions.append(dict(model_id=model_id,menu_id=int(test.menu_id.iloc[i]),true_period=test.provisional_period.iloc[i],
                predicted_period=pred[i],reference_period=classes[alternative],correct=bool(p==actual),rank=rank,
                feature=names[row.indices[j]],feature_repr=repr(names[row.indices[j]]),tfidf=float(row.data[j]),
                contrast_weight=float(weights[j]),contribution=float(effects[j]),
                intercept_contrast=bias,full_feature_sum_plus_intercept=total,decision_score_contrast=expected))
    pd.DataFrame(contributions).to_csv(folder/f'{model_id}_example_feature_contributions.csv',index=False)
    true_index=np.array([classes.index(x) for x in test.provisional_period])
    true_score=decisions[np.arange(len(test)),true_index]
    others=decisions.copy();others[np.arange(len(test)),true_index]=-np.inf
    return true_score-others.max(axis=1)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',default='runs/main');args=parser.parse_args()
    run=run_path(args.run_dir);c=config(run);seal=read(run/'MODEL_FREEZE.json')
    assert sha(run/'selection/selected_configurations.json')==seal['selection_sha256']
    for mid,value in seal['models'].items():assert sha(run/f'models/{mid}.joblib')==value
    lock=run/'FINAL_EVALUATION_LOCK.json'
    with lock.open('x',encoding='utf-8') as f:
        import json
        json.dump(dict(started_utc=utc(),model_freeze_sha256=sha(run/'MODEL_FREEZE.json'),
                       use='one frozen legacy exploratory evaluation; already seen in Round 1'),f,indent=2)
    frame=load_frame(run)
    dev=frame[frame.split.ne('test')].reset_index(drop=True)
    test=frame[frame.split.eq('test')].reset_index(drop=True)
    folder=run/'evaluation';folder.mkdir()
    analysis=run/'analysis';analysis.mkdir()
    comparison=[];all_predictions=[];all_errors=[];proxy=[]
    normalized_train=set(normalize_location(dev.loc[known_location(dev.location),'location']))
    normtest=normalize_location(test.location)
    eligible_location=known_location(test.location)
    is_unseen=eligible_location & ~normtest.isin(normalized_train)
    is_seen=eligible_location & normtest.isin(normalized_train)
    pd.DataFrame(dict(menu_id=test.menu_id,normalized_location=normtest,known_name=eligible_location,
                     unseen_name_in_final_training=is_unseen)).to_csv(analysis/'test_location_proxy_membership.csv',index=False)
    with threadpool_limits(limits=c['execution']['blas_threads']):
        for mid in c['models']:
            model=joblib.load(run/f'models/{mid}.joblib');start=time.perf_counter()
            if mid=='B0':
                pred=model.predict(np.zeros((len(test),1)));x=None
            else:
                x=model.named_steps['tfidf'].transform(test.text)
                pred=model.named_steps['classifier'].predict(x)
                assert np.array_equal(pred[:20],model.predict(test.text.iloc[:20]))
            seconds=time.perf_counter()-start
            row=save_evaluation(folder,mid,test,pred,c['labels'],dict(final_train_n=len(dev),
                transform_predict_seconds=seconds,model_bytes=(run/f'models/{mid}.joblib').stat().st_size,
                empty_feature_documents=0 if x is None else int((x.getnnz(axis=1)==0).sum()),
                feature_count=0 if x is None else x.shape[1],evaluation_role='legacy_exploratory'))
            comparison.append(row)
            p=pd.read_csv(folder/f'{mid}_predictions.csv',keep_default_na=False)
            p['text_excerpt']=test.text.str.replace('\n','; ',regex=False).str.slice(0,600)
            p['true_class_decision_margin']=np.nan if mid=='B0' else feature_analysis(mid,model,dev,test,x,pred,analysis,c['labels'])
            all_predictions.append(p)
            all_errors.append(p[~p.correct].copy())
            for name,mask in [('unseen_normalized_location',is_unseen),('seen_normalized_location',is_seen),('unknown_location',~eligible_location)]:
                if mask.any():
                    subset=test[mask]
                    # Incomplete-class subsets are descriptive only; six-class
                    # Macro-F1 / balanced accuracy would not be comparable.
                    values=score(subset.provisional_period,pred[mask],c['labels']) if subset.provisional_period.nunique()==len(c['labels']) else dict(
                        accuracy=float(np.mean(subset.provisional_period.to_numpy()==pred[mask])),macro_f1=np.nan,balanced_accuracy=np.nan)
                    proxy.append(dict(model_id=mid,subset=name,n=int(mask.sum()),n_classes=int(subset.provisional_period.nunique()),**values))
                    per=__import__('common').per_class(subset.provisional_period,pred[mask],c['labels'])
                    per.to_csv(analysis/f'{mid}_{name}_per_class.csv',index=False)
            print(f"FINAL {mid}: Accuracy={row['accuracy']:.6f}, Macro-F1={row['macro_f1']:.6f}, Balanced={row['balanced_accuracy']:.6f}",flush=True)
    pd.DataFrame(comparison).to_csv(folder/'model_comparison.csv',index=False)
    pd.concat([pd.read_csv(folder/f'{mid}_per_class.csv') for mid in c['models']],ignore_index=True).to_csv(folder/'all_models_per_class.csv',index=False)
    flat=[]
    for mid in c['models']:
        cm=pd.read_csv(folder/f'{mid}_confusion_matrix.csv',index_col=0)
        for actual in c['labels']:
            for prediction in c['labels']:
                flat.append(dict(model_id=mid,true_period=actual,predicted_period=prediction,count=int(cm.loc[actual,prediction])))
    pd.DataFrame(flat).to_csv(folder/'confusion_matrices_long.csv',index=False)
    errors=pd.concat(all_errors,ignore_index=True)
    errors.to_csv(analysis/'test_errors_all.csv',index=False)
    examples=errors.sort_values('true_class_decision_margin',na_position='last').groupby(['model_id','provisional_period'],sort=False).head(3)
    examples.to_csv(analysis/'error_examples_by_class.csv',index=False)
    pivot=pd.concat(all_predictions).pivot(index='menu_id',columns='model_id',values='predicted_period')
    disagreement=test[['menu_id','year','provisional_period','location']].merge(pivot,on='menu_id')
    disagreement=disagreement[disagreement[['M1','M2','M3']].nunique(axis=1).gt(1)]
    disagreement.to_csv(analysis/'learning_model_disagreements.csv',index=False)
    overlap=[]
    for a,b in [('M1','M2'),('M1','M3'),('M2','M3')]:
        pa=pivot.loc[test.menu_id,a].to_numpy();pb=pivot.loc[test.menu_id,b].to_numpy();y=test.provisional_period.to_numpy()
        overlap.append(dict(model_a=a,model_b=b,both_correct=int(((pa==y)&(pb==y)).sum()),
            only_a_correct=int(((pa==y)&(pb!=y)).sum()),only_b_correct=int(((pa!=y)&(pb==y)).sum()),
            both_wrong=int(((pa!=y)&(pb!=y)).sum()),prediction_disagreements=int((pa!=pb).sum())))
    pd.DataFrame(overlap).to_csv(analysis/'paired_error_counts.csv',index=False)
    pd.DataFrame(proxy).to_csv(analysis/'location_proxy_comparison.csv',index=False)
    dump(run/'FINAL_EVALUATION_COMPLETE.json',dict(completed_utc=utc(),test_n=len(test),final_train_n=len(dev),
        model_comparison_sha256=sha(folder/'model_comparison.csv'),model_freeze_sha256=sha(run/'MODEL_FREEZE.json'),
        selection_sha256=seal['selection_sha256'],models_unchanged=True,parameter_changes_after_evaluation=False,
        interpretation='Descriptive frozen comparison on previously inspected legacy test. Location subset is a string-name proxy, not strict independent institution evaluation.'))


if __name__=='__main__':main()
