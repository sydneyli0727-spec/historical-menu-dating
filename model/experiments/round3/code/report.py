"""Assemble Round 3 report and CSV handoff from already evaluated artifacts."""
from __future__ import annotations
import argparse
import shutil
from datetime import datetime,timedelta,timezone
import numpy as np
import pandas as pd
from common import BASE,ROOT,run_path,read,dump,sha,utc

NAMES={'B0':'Majority','M1':'Word TF-IDF + Linear SVM','M2':'Word TF-IDF + Logistic Regression','M3':'Character TF-IDF + Linear SVM'}


def table(df,columns=None):
    if columns is not None:df=df[columns]
    rows=[]
    for r in df.itertuples(index=False,name=None):
        rows.append('| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in r)+' |')
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+rows)


def fmt(df,columns):
    df=df.copy()
    for col in columns:df[col]=df[col].map(lambda x:f'{x:.4f}' if pd.notna(x) else '—')
    return df


def localtime(s):return datetime.fromisoformat(s).astimezone(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',default='runs/main');args=p.parse_args()
    run=run_path(args.run_dir)
    complete=read(run/'FINAL_EVALUATION_COMPLETE.json');selection=read(run/'selection/selected_configurations.json')
    c=read(run/'frozen_config.json');source=read(run/'source_manifest.json');env=read(run/'environment.json')
    test=pd.read_csv(run/'evaluation/model_comparison.csv');val=pd.read_csv(run/'selection/validation_comparison.csv')
    cv=pd.read_csv(run/'selection/cv_summary.csv');resources=pd.read_csv(run/'final_training_resources.csv')
    per=pd.read_csv(run/'evaluation/all_models_per_class.csv')
    pairs=pd.read_csv(run/'analysis/paired_error_counts.csv')
    proxy=pd.read_csv(run/'analysis/location_proxy_comparison.csv')
    # First evaluation retained raw descriptive metrics for a four-class unknown
    # subset. Keep raw file for audit; suppress incomparable six-class metrics
    # in the validated analysis and handoff. No model or prediction changes.
    proxy.loc[proxy.n_classes.lt(len(c['labels'])),['macro_f1','balanced_accuracy']]=np.nan
    proxy.to_csv(run/'analysis/location_proxy_comparison_validated.csv',index=False)
    dump(run/'analysis/subset_metric_validation.json',dict(utc=utc(),rule='Macro-F1 and balanced accuracy unavailable when subset lacks any of the six classes',
        changed_predictions=False,core_metrics_changed=False,raw_source='location_proxy_comparison.csv',
        validated_output='location_proxy_comparison_validated.csv'))
    handoff=run/'handoff';handoff.mkdir(exist_ok=True)
    chosen=selection['chosen_C']
    test['method']=test.model_id.map(NAMES);test['selected_C']=test.model_id.map(chosen).fillna(0)
    test['preselected_on_validation']=test.model_id.eq(selection['preselected_system'])
    for filename,frame in [('model_comparison_test.csv',test),('model_comparison_validation.csv',val),
                           ('per_class_metrics.csv',per),('location_proxy_comparison.csv',proxy),('cv_summary.csv',cv)]:
        frame.to_csv(handoff/filename,index=False,encoding='utf-8-sig')
    for old,new in [('evaluation/confusion_matrices_long.csv','confusion_matrices_long.csv'),
                    ('analysis/error_examples_by_class.csv','error_examples.csv'),
                    ('analysis/paired_error_counts.csv','paired_error_counts.csv'),
                    ('analysis/learning_model_disagreements.csv','model_disagreements.csv')]:
        pd.read_csv(run/old).to_csv(handoff/new,index=False,encoding='utf-8-sig')
    top=pd.concat([pd.read_csv(run/f'analysis/{mid}_top_features.csv',keep_default_na=False) for mid in ['M1','M2','M3']],ignore_index=True)
    top.to_csv(handoff/'top_features.csv',index=False,encoding='utf-8-sig')
    contributions=pd.concat([pd.read_csv(run/f'analysis/{mid}_example_feature_contributions.csv',keep_default_na=False) for mid in ['M1','M2','M3']],ignore_index=True)
    contributions.to_csv(handoff/'example_feature_contributions.csv',index=False,encoding='utf-8-sig')
    long=[]
    for stage,df in [('validation',val),('legacy_test',test)]:
        for row in df.to_dict('records'):
            for metric in ['macro_f1','accuracy','balanced_accuracy']:
                long.append(dict(protocol=c['protocol_id'],run_id=args.run_dir,stage=stage,model_id=row['model_id'],method=NAMES[row['model_id']],
                    metric=metric,value=row[metric],support=row['n'],train_n=row.get('train_n',row.get('final_train_n')),
                    selected_C=chosen.get(row['model_id'],0),test_history='previously inspected legacy benchmark' if stage=='legacy_test' else 'development validation'))
    pd.DataFrame(long).to_csv(handoff/'metrics_long_for_presentation.csv',index=False,encoding='utf-8-sig')
    matrix=pd.read_csv(run/'evaluation/confusion_matrices_long.csv')
    confusions=matrix[matrix.true_period.ne(matrix.predicted_period)].sort_values(['model_id','count'],ascending=[True,False]).groupby('model_id').head(5)
    confusions.to_csv(handoff/'top_confusions.csv',index=False,encoding='utf-8-sig')
    selected_cv=[]
    for mid in c['models']:
        z=cv[cv.model_id.eq(mid) & cv.C.eq(chosen.get(mid,0))].iloc[0].to_dict();selected_cv.append(z)
    best_test=test.sort_values('macro_f1',ascending=False).iloc[0]
    selected=selection['preselected_system'];selected_test=test[test.model_id.eq(selected)].iloc[0]
    f1wide=per.pivot(index='period',columns='model_id',values='f1').reindex(c['labels'])
    f1wide.insert(0,'support',per[per.model_id.eq('M1')].set_index('period').support)
    f1wide=f1wide.reset_index()
    best_class=per[per.model_id.eq(best_test.model_id)].sort_values('f1',ascending=False)
    early=best_class[best_class.period.eq('pre1900')].iloc[0]
    feature_rows=[]
    for mid in ['M1','M2','M3']:
        for label in c['labels']:
            group=top[top.model_id.eq(mid)&top.period.eq(label)].sort_values('rank').head(5)
            feature_rows.append(dict(model=mid,period=label,features=', '.join(group.feature_repr)))
    word_terms=pd.DataFrame([x for x in feature_rows if x['model']=='M1'])
    m1=test[test.model_id.eq('M1')].iloc[0];m2=test[test.model_id.eq('M2')].iloc[0];m3=test[test.model_id.eq('M3')].iloc[0]
    pair13=pairs[pairs.model_a.eq('M1') & pairs.model_b.eq('M3')].iloc[0]
    res=resources.merge(test[['model_id','transform_predict_seconds','model_bytes']],on='model_id')
    res['model_mib']=res.model_bytes/2**20
    resource_table=fmt(res[['model_id','feature_count','feature_fit_seconds','classifier_fit_seconds','transform_predict_seconds','model_mib']],
                       ['feature_fit_seconds','classifier_fit_seconds','transform_predict_seconds','model_mib'])
    cv_table=fmt(pd.DataFrame(selected_cv)[['model_id','C','mean_macro_f1','sd_macro_f1','mean_accuracy','mean_balanced_accuracy']],
                 ['mean_macro_f1','sd_macro_f1','mean_accuracy','mean_balanced_accuracy'])
    eval_table=fmt(test[['model_id','method','selected_C','accuracy','macro_f1','balanced_accuracy']],['accuracy','macro_f1','balanced_accuracy'])
    val_table=fmt(val[['model_id','C','accuracy','macro_f1','balanced_accuracy']],['accuracy','macro_f1','balanced_accuracy'])
    selected_per=per[per.model_id.eq(selected)].set_index('period').reindex(c['labels']).reset_index()
    final_order=read(run/'MODEL_FREEZE.json')
    report=f'''# NYPL 菜单年代分类 Round 3 实验报告

本轮完成 B0、M1、M2、M3 的真实训练、27 次学习系统交叉验证拟合、验证集选择、统一重训与一次性旧测试评价。最终模型、逐菜单预测、错误案例、特征贡献及供 A 使用的 CSV 均已保存；没有重新下载或清洗原始数据，没有改变六时期标签，没有覆盖第一轮成果，也没有生成 EDA 图表或 PPT。

**主要结果：** 旧测试集上 M1（词 TF-IDF + 线性 SVM）的描述性 Macro-F1 最高，为 {m1.macro_f1:.4f}，accuracy 为 {m1.accuracy:.2%}。验证集预先选定的是 {selected}，其测试 Macro-F1 为 {selected_test.macro_f1:.4f}。验证阶段 M1 与 M2 几乎持平，字符模型本轮未提高整体分数。这个排序仅描述已披露的历史测试集，不构成新外部测试或显著性证明。

## 1 数据与评价协议

继续使用现有 `data/processed/menus_model.csv.gz`：16,940 份菜单、15 个原字段，六类标签及年代边界不变。每份菜单是一条样本，输入只有已经清洗并按换行连接的菜品名称；年份、menu_id、地点、机构、状态和原始表中的时间统计均未进入特征。

原划分复制到本运行目录，样本保持完全一致：

{table(pd.read_csv(run/'split_class_counts.csv'))}

- train 10,162：只在这里做三折 StratifiedGroupKFold，按 duplicate_group 隔离。
- validation 3,389：各系统的 C 先由 CV 选定，再统一比较验证表现。
- test 3,389：第一轮已查看，本轮明确作为 legacy exploratory benchmark；没有进入任何拟合或参数选择。
- 最终所有系统都用相同 train+validation 的 13,551 份菜单重训，再评价同一 test。模型训练 ID 哈希完全一致。

本轮用户将机构评价降为可选扩展，因此没有实施 Round 2 较复杂的预留机构测试方案；核心阶段保留原划分，避免人工实体匹配拖慢比较。只完成了测试预测的未见标准化地点名称子集分析，不能替代独立机构留出。

在开始训练前冻结 `frozen_config.json`、`split_assignments.csv`、`cv_folds.csv` 和输入哈希。模型选择冻结时间（Asia/Singapore）为 {localtime(selection['frozen_utc'])}；最终模型冻结为 {localtime(final_order['frozen_utc'])}；统一评价完成为 {localtime(complete['completed_utc'])}。训练入口不输出 test 分数，评价入口不训练模型，并用一次性锁防止在同一运行中反复调参/评价。

重复组、相同文本哈希、页面 image_id / uuid、已确认近重复边没有跨原集合。每个 CV 折也检查重复组隔离。TF-IDF 的词表和 IDF 在相应训练折内拟合；每次 IDF 依据训练 document frequency 重算，误差为 0。最终词 TF-IDF 也仅由 13,551 份开发数据拟合，M1 与 M2 共用相同矩阵、词表和 IDF。

这些检查覆盖已识别的重复关系，不证明所有机构模板都已隔离。所有旧文件的保护哈希与本轮验证结果分别保存在 `source_manifest.json` 和 `verification.json`。

## 2 模型与小范围选参

| 系统 | 算法 | 文本表示 |
| --- | --- | --- |
| B0 | DummyClassifier，训练多数类 | 无文本；总是预测 1900s |
| M1 | LinearSVC，OvR、L2、squared hinge | 词 unigram TF-IDF |
| M2 | LogisticRegression，L2、lbfgs、多项对数损失 | 与 M1 相同的词 unigram TF-IDF |
| M3 | LinearSVC，与 M1 相同损失和类权重设定 | char_wb 字符 3–5 gram TF-IDF |

M1 对 M2 是算法对照；M1 对 M3 是表示对照，两者都用 SVM，但各自独立选择 C。因此后者比较的是“分别做相同预算优化的表示系统”，不是固定 C 后的纯表示消融。

词表示：min_df=3、max_features=40000、sublinear_tf=True、L2 归一、Unicode 去变音符、只保留至少两个字母的词，不做英文停用词过滤。字符表示：char_wb、ngram_range=(3,5)、min_df=3、max_features=100000、sublinear_tf=True、L2 归一。char_wb 在单词边界内提取字符片段，不将两道菜串成词组。

三套学习系统均只搜索 C∈{{0.3,1,3}}；class_weight 固定 balanced，按各折训练标签计算。SVM max_iter=10000；LR max_iter=2000。所有拟合收敛，没有扩大网格、重采样或丢弃多数类菜单。矩阵保持稀疏，BLAS 线程限制为 4，模型顺序运行。

每个模型选平均 CV Macro-F1 最高的 C，严格同分时选较小 C。各系统选定配置的 CV 结果如下，折间标准差是描述性波动，不是置信区间：

{table(cv_table)}

完整九组参数、三折的得分与 OOF 预测见 `selection/cv_summary.csv`、`cv_fold_metrics.csv` 和 `cv_out_of_fold_predictions.csv.gz`。CV 中 B0 的 fit_seconds=0 为未计时占位，不作为运行速度证据。

验证集结果（全部只用同样 10,162 份 train 拟合）：

{table(val_table)}

按最大 validation Macro-F1 规则预选 {selected}。M2 仅比 M1 高 {float(val.loc[val.model_id.eq('M2'),'macro_f1'].iloc[0]-val.loc[val.model_id.eq('M1'),'macro_f1'].iloc[0]):.8f}，不能解释成实际显著优势。系统清单与 C 在测试评价前已冻结；本轮没有根据测试排序改选模型或重新调参。

## 3 统一测试结果

{table(eval_table)}

所有行的最终训练数都是 13,551，测试数都是 3,389，可以在本表内比较。M1 比 M2 的 accuracy 高 {(m1.accuracy-m2.accuracy)*100:.2f} 个百分点、Macro-F1 高 {m1.macro_f1-m2.macro_f1:.4f}；M2 的 balanced accuracy 高 {m2.balanced_accuracy-m1.balanced_accuracy:.4f}，反映两种损失在 precision/recall 上的取舍，不能只据一个指标宣布全面胜出。

M3 相对 M1 的 accuracy 变化为 {(m3.accuracy-m1.accuracy)*100:.2f} 个百分点、Macro-F1 变化为 {m3.macro_f1-m1.macro_f1:.4f}。没有观察到字符表示整体提升；这一结论限于当前输入清洗、char_wb 3–5、min_df、特征上限与本次划分，不证明所有字符方法都不适合。

第一轮 M1 的 test accuracy 为 79.08%、Macro-F1 为 0.7636，而这里为 {m1.accuracy:.2%}/{m1.macro_f1:.4f}。同时改变了训练规模（10,162 → 13,551）和 C（1 → 0.3），不能把差值归功于算法创新，也不能据此声称获得新的独立泛化改进。

本轮按用户要求没有开展大量 bootstrap 或显著性检验。几千分之一的 Macro-F1 差异和一次划分的排序应作为有限证据。

## 4 哪些时期易识别、哪些容易混淆

各类 F1 与共同测试支持数：

{table(fmt(f1wide,['B0','M1','M2','M3']))}

M1 的最高类别 F1 为 {best_class.iloc[0].period}（{best_class.iloc[0].f1:.4f}），pre1900 为 {early.f1:.4f}。早期类别范围宽、与 1900s 接近，单纯菜名存在边界困难。后期宽类分数较高，也不能说明模型可区分该类内部的具体十年。

验证预选系统 {selected} 的完整 precision/recall/F1：

{table(fmt(selected_per[['period','precision','recall','f1','support']],['precision','recall','f1']))}

所有四个系统的完整 24 行 per-class precision/recall/F1/support 位于 `evaluation/all_models_per_class.csv` 和 `handoff/per_class_metrics.csv`。原始混淆计数同时保留 6×6 方阵与长表，没有用归一化值替代原始数量。

M1 最多的非对角混淆：

{table(confusions[confusions.model_id.eq('M1')][['true_period','predicted_period','count']])}

模型错误并非完全相同。M1 与 M3 共有 {int(pair13.both_correct)} 份判断正确、{int(pair13.both_wrong)} 份共同错误；{int(pair13.only_b_correct)} 份仅 M3 正确、{int(pair13.only_a_correct)} 份仅 M1 正确，预测类别不同的共有 {int(pair13.prediction_disagreements)} 份。说明字符信号有局部互补，本轮没有据此追加集成模型。

错误案例文件保留 menu_id、真实年份、真实/预测时期、地点、状态、菜品数和截取的菜名文本。`test_errors_all.csv` 保存所有错误；`error_examples_by_class.csv` 每个模型、每个有错误的真实类别最多取 3 例。学习模型按较负的真实类别决策 margin 选典型错例；它不是校准概率，也不能跨模型直接比较 margin 大小。文本截断只用于展示，训练与评价用的是完整菜单文本。

## 5 重要词汇与字符特征

M1 每类正权重较高的前五个词：

{table(word_terms[['period','features']])}

所有学习系统每类前 30 个正权重特征见 `analysis/M*_top_features.csv` 与合并的 `handoff/top_features.csv`。字符特征同时保存 feature 与 feature_repr，以便区分前后边界空格。表中还给出开发集中出现该特征的菜单数、该类出现数与比例，避免把一个罕见高权重词直接当作普遍历史趋势。

这些系数说明当前训练样本中的分类相关性，不是某菜首次出现的年份，也不是饮食演变的因果证据。品牌、语言、机构专用词和转录拼写都可能具有高权重。不同算法的系数尺度也不能直接比较。

`example_feature_contributions.csv` 为每个学习系统、各时期的首个正确/错误实例导出局部线性解释：TF-IDF ×（预测类权重 − 真实类/次高类权重）。全部特征贡献之和加截距差已与模型实际 decision score 差核对；文件只展示绝对贡献最大的 12 项，展示项本身不保证加总等于完整分数。

三种学习系统在 test 中各有 {int(m1.empty_feature_documents)} / {int(m2.empty_feature_documents)} / {int(m3.empty_feature_documents)} 份全零特征菜单；字符表示也未完全解决词汇覆盖问题。全零不等于空菜单，它可能意味着训练词表无法覆盖该菜单的文字。

## 6 轻量未见地点名称分析

正式、经人工实体解析的机构独立训练/测试未开展。为不拖慢核心实验，本轮只使用已经冻结模型的同一批 test 预测，按地点做描述性子集分析：对 location 进行 Unicode、大小写与标点归一；未见指该名称未在最终 13,551 份开发菜单中出现。未知/未给出机构的名称单列，不从核心训练或测试删除。

{table(fmt(proxy[proxy.subset.ne('unknown_location')][['model_id','subset','n','accuracy','macro_f1','balanced_accuracy']],['accuracy','macro_f1','balanced_accuracy']))}

已见/未见名称子集覆盖六类；另有 42 份未知名称菜单，只覆盖四类，因此其六类 Macro-F1 与 balanced accuracy 在 validated 表和 handoff 中留空，仅保留 accuracy/support。首次评价保存的 raw 子集表保留供审计，不能拿其不完整类别指标与六类主结果比较。

该分析只说明字面名称层面的分布差异，不是严格 Unseen-Institution Evaluation：机构别名、不同船只与运营主体、更名、分店都未人工归一；而且各子集类别组成不同。同一机构可能以不同名称进入两侧。**不能把差距全部解释为机构记忆，也不能声称已测得完全新餐厅的泛化准确率。** 本轮没有为这个扩展改变主划分、做额外调参或重训。

## 7 资源与复现

{table(resource_table)}

时间单位为秒，模型大小为 MiB。M1/M2 共用一次词特征构建，表中重复列出的特征耗时不能相加当作实际总耗时；classifier_fit_seconds 为各学习分类器本身拟合时间。B0 的最终计时包含小模型序列化。预测计时包含 transform，学习系统还包含前 20 条 pipeline 一致性复核，不是严格微基准。

字符特征更多、提取与预测明显更慢，本轮分数没有抵消这部分成本。所记录 RSS 是特定检查点的进程内存，**不是峰值内存测量**，不能把它称作峰值显存或训练最大内存。

实际环境：Python {env['python'].split()[0]}；{env['versions']}；{env['cpu_logical_threads']} 逻辑 CPU，{env['physical_memory_gib']:.1f} GiB 物理内存；没有使用 GPU。完整平台、解释器、BLAS 线程信息在 `environment.json` 与 `threadpools_*.json`。原数据未修改，旧文件哈希校核由 verify.py 完成。

复现命令与每个文件用途见 Round 3 README。新运行需要使用不同的 `--run-dir`，默认入口拒绝覆盖已有运行和重复 test 评价。固定随机种子、实际菜单 ID、配置与依赖版本用于复现；跨硬件/BLAS 环境可能有末位浮点差异，不保证二进制模型逐字节相同。

## 8 交付与完成范围

| 完成情况 | 内容 |
| --- | --- |
| 实际完成 | 四系统核心比较；九组 C 配置、三折 CV；验证选择；统一 train+validation 重训；旧测试最终评价 |
| 实际完成 | 全部指标、per-class、混淆原始计数、逐菜单预测、全部错误、典型错例、模型分歧 |
| 实际完成 | 训练特征系数、出现频次、示例局部贡献、配置/模型/环境/划分/哈希、供 A 的 CSV |
| 实际完成的轻量扩展 | 未见标准化地点名称子集诊断，非严格机构独立试验 |
| 未完成的扩展 | 经实体核验的机构独立训练/测试；当前名称不能作为已验证真实机构 ID |
| 本轮未开展 | Transformer、复杂集成、大量 bootstrap、重新 EDA、PPT、年代边界或回归任务变更 |

供 A 的主要文件为 `handoff/model_comparison_test.csv`、`metrics_long_for_presentation.csv`、`per_class_metrics.csv`、`confusion_matrices_long.csv`；供第四位组员解释的文件还包括 `top_features.csv`、`example_feature_contributions.csv`、`error_examples.csv`、`paired_error_counts.csv` 和本报告。CSV 使用 UTF-8 BOM 便于 Excel 读取，原始训练数据格式完全不变。

目前最重要的局限仍是已曝光测试集、机构/语言/模板与时期混杂、来源标签与页面关联噪声，以及不等宽时期。后续优先在这些证据边界内撰写课程报告，再考虑人工审核少量机构别名与关键错例；不能只因更复杂模型可能提高分数就扩大技术范围。
'''
    (run/'ROUND3_REPORT_ZH.md').write_text(report,encoding='utf-8')
    notes=f'''# Round 3 模型结果交接说明

当前运行：{args.run_dir}。所有主测试行都使用相同 13,551 份训练菜单和 3,389 份测试菜单。

- model_comparison_test.csv：冻结后的旧测试结果；不是新外部测试。
- model_comparison_validation.csv：训练数 10,162、验证数 3,389，用于开发选择；不能与最终训练规模混为同一条件。
- metrics_long_for_presentation.csv：适合 A 做并列模型图；必须保留 stage 与 train_n。
- per_class_metrics.csv：六类、四系统的 precision/recall/F1/support。
- confusion_matrices_long.csv：原始计数，行是真实类别，列是预测类别；每模型合计 3,389。
- cv_summary.csv：九组学习配置的三折均值与标准差；是开发结果。
- top_features.csv：相关性系数及训练出现数；字符边界请用 feature_repr 查看。
- error_examples.csv：每真实类最多 3 例，按模型决策错距选取；非随机代表样本。
- model_disagreements.csv / paired_error_counts.csv：不同模型错误的互补与重叠。
- location_proxy_comparison.csv：字面地点名称诊断，不能标作严格新机构独立测试。

验证预选系统：{selected}；测试最高描述性 Macro-F1：{best_test.model_id}。不要将这两个概念互换，也不要把第一轮 79.08% 与本轮分差全部归因于算法。

主比较已完成；没有生成展示图表、EDA 或幻灯片。CSV 为 UTF-8 BOM。
'''
    (handoff/'HANDOFF_NOTES_ZH.md').write_text(notes,encoding='utf-8')
    dump(run/'report_build.json',dict(utc=utc(),performed_training=False,report_sha256=sha(run/'ROUND3_REPORT_ZH.md'),
                                    source_evaluation_sha256=sha(run/'evaluation/model_comparison.csv')))
    print('Report and handoff generated:',run/'ROUND3_REPORT_ZH.md',flush=True)


if __name__=='__main__':main()
