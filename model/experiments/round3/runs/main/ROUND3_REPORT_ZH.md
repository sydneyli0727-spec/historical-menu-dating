# NYPL 菜单年代分类 Round 3 实验报告

本轮完成 B0、M1、M2、M3 的真实训练、27 次学习系统交叉验证拟合、验证集选择、统一重训与一次性旧测试评价。最终模型、逐菜单预测、错误案例、特征贡献及供 A 使用的 CSV 均已保存；没有重新下载或清洗原始数据，没有改变六时期标签，没有覆盖第一轮成果，也没有生成 EDA 图表或 PPT。

**主要结果：** 旧测试集上 M1（词 TF-IDF + 线性 SVM）的描述性 Macro-F1 最高，为 0.7858，accuracy 为 80.85%。验证集预先选定的是 M2，其测试 Macro-F1 为 0.7816。验证阶段 M1 与 M2 几乎持平，字符模型本轮未提高整体分数。这个排序仅描述已披露的历史测试集，不构成新外部测试或显著性证明。

## 1 数据与评价协议

继续使用现有 `data/processed/menus_model.csv.gz`：16,940 份菜单、15 个原字段，六类标签及年代边界不变。每份菜单是一条样本，输入只有已经清洗并按换行连接的菜品名称；年份、menu_id、地点、机构、状态和原始表中的时间统计均未进入特征。

原划分复制到本运行目录，样本保持完全一致：

| provisional_period | test | train | validation |
| --- | --- | --- | --- |
| pre1900 | 362 | 1079 | 367 |
| 1900s | 1408 | 4259 | 1410 |
| 1910s | 698 | 2086 | 693 |
| 1920_1939 | 333 | 969 | 323 |
| 1940_1959 | 295 | 891 | 312 |
| 1960plus | 293 | 878 | 284 |

- train 10,162：只在这里做三折 StratifiedGroupKFold，按 duplicate_group 隔离。
- validation 3,389：各系统的 C 先由 CV 选定，再统一比较验证表现。
- test 3,389：第一轮已查看，本轮明确作为 legacy exploratory benchmark；没有进入任何拟合或参数选择。
- 最终所有系统都用相同 train+validation 的 13,551 份菜单重训，再评价同一 test。模型训练 ID 哈希完全一致。

本轮用户将机构评价降为可选扩展，因此没有实施 Round 2 较复杂的预留机构测试方案；核心阶段保留原划分，避免人工实体匹配拖慢比较。只完成了测试预测的未见标准化地点名称子集分析，不能替代独立机构留出。

在开始训练前冻结 `frozen_config.json`、`split_assignments.csv`、`cv_folds.csv` 和输入哈希。模型选择冻结时间（Asia/Singapore）为 2026-11-08T16:02:44+08:00；最终模型冻结为 2026-11-08T16:03:37+08:00；统一评价完成为 2026-11-08T16:04:32+08:00。训练入口不输出 test 分数，评价入口不训练模型，并用一次性锁防止在同一运行中反复调参/评价。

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

三套学习系统均只搜索 C∈{0.3,1,3}；class_weight 固定 balanced，按各折训练标签计算。SVM max_iter=10000；LR max_iter=2000。所有拟合收敛，没有扩大网格、重采样或丢弃多数类菜单。矩阵保持稀疏，BLAS 线程限制为 4，模型顺序运行。

每个模型选平均 CV Macro-F1 最高的 C，严格同分时选较小 C。各系统选定配置的 CV 结果如下，折间标准差是描述性波动，不是置信区间：

| model_id | C | mean_macro_f1 | sd_macro_f1 | mean_accuracy | mean_balanced_accuracy |
| --- | --- | --- | --- | --- | --- |
| B0 | 0.0 | 0.0984 | 0.0005 | 0.4191 | 0.1667 |
| M1 | 0.3 | 0.7583 | 0.0030 | 0.7891 | 0.7642 |
| M2 | 3.0 | 0.7625 | 0.0062 | 0.7853 | 0.7766 |
| M3 | 1.0 | 0.7576 | 0.0012 | 0.7888 | 0.7592 |

完整九组参数、三折的得分与 OOF 预测见 `selection/cv_summary.csv`、`cv_fold_metrics.csv` 和 `cv_out_of_fold_predictions.csv.gz`。CV 中 B0 的 fit_seconds=0 为未计时占位，不作为运行速度证据。

验证集结果（全部只用同样 10,162 份 train 拟合）：

| model_id | C | accuracy | macro_f1 | balanced_accuracy |
| --- | --- | --- | --- | --- |
| B0 | 0.0 | 0.4161 | 0.0979 | 0.1667 |
| M1 | 0.3 | 0.8008 | 0.7718 | 0.7779 |
| M2 | 3.0 | 0.7914 | 0.7718 | 0.7874 |
| M3 | 1.0 | 0.7979 | 0.7694 | 0.7739 |

按最大 validation Macro-F1 规则预选 M2。M2 仅比 M1 高 0.00001896，不能解释成实际显著优势。系统清单与 C 在测试评价前已冻结；本轮没有根据测试排序改选模型或重新调参。

## 3 统一测试结果

| model_id | method | selected_C | accuracy | macro_f1 | balanced_accuracy |
| --- | --- | --- | --- | --- | --- |
| B0 | Majority | 0.0 | 0.4155 | 0.0978 | 0.1667 |
| M1 | Word TF-IDF + Linear SVM | 0.3 | 0.8085 | 0.7858 | 0.7933 |
| M2 | Word TF-IDF + Logistic Regression | 3.0 | 0.7999 | 0.7816 | 0.7967 |
| M3 | Character TF-IDF + Linear SVM | 1.0 | 0.8055 | 0.7797 | 0.7841 |

所有行的最终训练数都是 13,551，测试数都是 3,389，可以在本表内比较。M1 比 M2 的 accuracy 高 0.86 个百分点、Macro-F1 高 0.0042；M2 的 balanced accuracy 高 0.0034，反映两种损失在 precision/recall 上的取舍，不能只据一个指标宣布全面胜出。

M3 相对 M1 的 accuracy 变化为 -0.30 个百分点、Macro-F1 变化为 -0.0061。没有观察到字符表示整体提升；这一结论限于当前输入清洗、char_wb 3–5、min_df、特征上限与本次划分，不证明所有字符方法都不适合。

第一轮 M1 的 test accuracy 为 79.08%、Macro-F1 为 0.7636，而这里为 80.85%/0.7858。同时改变了训练规模（10,162 → 13,551）和 C（1 → 0.3），不能把差值归功于算法创新，也不能据此声称获得新的独立泛化改进。

本轮按用户要求没有开展大量 bootstrap 或显著性检验。几千分之一的 Macro-F1 差异和一次划分的排序应作为有限证据。

## 4 哪些时期易识别、哪些容易混淆

各类 F1 与共同测试支持数：

| period | support | B0 | M1 | M2 | M3 |
| --- | --- | --- | --- | --- | --- |
| pre1900 | 362 | 0.0000 | 0.5997 | 0.6107 | 0.5864 |
| 1900s | 1408 | 0.5870 | 0.8435 | 0.8326 | 0.8447 |
| 1910s | 698 | 0.0000 | 0.8644 | 0.8615 | 0.8622 |
| 1920_1939 | 333 | 0.0000 | 0.7735 | 0.7655 | 0.7573 |
| 1940_1959 | 295 | 0.0000 | 0.7797 | 0.7653 | 0.7747 |
| 1960plus | 293 | 0.0000 | 0.8539 | 0.8539 | 0.8529 |

M1 的最高类别 F1 为 1910s（0.8644），pre1900 为 0.5997。早期类别范围宽、与 1900s 接近，单纯菜名存在边界困难。后期宽类分数较高，也不能说明模型可区分该类内部的具体十年。

验证预选系统 M2 的完整 precision/recall/F1：

| period | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| pre1900 | 0.5282 | 0.7238 | 0.6107 | 362 |
| 1900s | 0.8785 | 0.7912 | 0.8326 | 1408 |
| 1910s | 0.8677 | 0.8553 | 0.8615 | 698 |
| 1920_1939 | 0.7713 | 0.7598 | 0.7655 | 333 |
| 1940_1959 | 0.7679 | 0.7627 | 0.7653 | 295 |
| 1960plus | 0.8228 | 0.8874 | 0.8539 | 293 |

所有四个系统的完整 24 行 per-class precision/recall/F1/support 位于 `evaluation/all_models_per_class.csv` 和 `handoff/per_class_metrics.csv`。原始混淆计数同时保留 6×6 方阵与长表，没有用归一化值替代原始数量。

M1 最多的非对角混淆：

| true_period | predicted_period | count |
| --- | --- | --- |
| 1900s | pre1900 | 156 |
| pre1900 | 1900s | 120 |
| 1900s | 1910s | 65 |
| 1910s | 1900s | 51 |
| 1940_1959 | 1960plus | 40 |

模型错误并非完全相同。M1 与 M3 共有 2636 份判断正确、555 份共同错误；94 份仅 M3 正确、104 份仅 M1 正确，预测类别不同的共有 253 份。说明字符信号有局部互补，本轮没有据此追加集成模型。

错误案例文件保留 menu_id、真实年份、真实/预测时期、地点、状态、菜品数和截取的菜名文本。`test_errors_all.csv` 保存所有错误；`error_examples_by_class.csv` 每个模型、每个有错误的真实类别最多取 3 例。学习模型按较负的真实类别决策 margin 选典型错例；它不是校准概率，也不能跨模型直接比较 margin 大小。文本截断只用于展示，训练与评价用的是完整菜单文本。

## 5 重要词汇与字符特征

M1 每类正权重较高的前五个词：

| period | features |
| --- | --- |
| pre1900 | 'quail', 'la', 'strawberries', 'timbales', 'jouet' |
| 1900s | 'seal', 'beef', 'thee', 'curry', 'kompott' |
| 1910s | 'grape', 'mumm', 'clysmic', 'cordon', 'cotuit' |
| 1920_1939 | 'olives', 'buche', 'moka', 'corbeille', 'gourmandises' |
| 1940_1959 | 'juice', 'grapefruit', 'petit', 'beaulieu', 'broccoli' |
| 1960plus | 'sauteed', 'juice', 'fries', 'glazed', 'iceberg' |

所有学习系统每类前 30 个正权重特征见 `analysis/M*_top_features.csv` 与合并的 `handoff/top_features.csv`。字符特征同时保存 feature 与 feature_repr，以便区分前后边界空格。表中还给出开发集中出现该特征的菜单数、该类出现数与比例，避免把一个罕见高权重词直接当作普遍历史趋势。

这些系数说明当前训练样本中的分类相关性，不是某菜首次出现的年份，也不是饮食演变的因果证据。品牌、语言、机构专用词和转录拼写都可能具有高权重。不同算法的系数尺度也不能直接比较。

`example_feature_contributions.csv` 为每个学习系统、各时期的首个正确/错误实例导出局部线性解释：TF-IDF ×（预测类权重 − 真实类/次高类权重）。全部特征贡献之和加截距差已与模型实际 decision score 差核对；文件只展示绝对贡献最大的 12 项，展示项本身不保证加总等于完整分数。

三种学习系统在 test 中各有 1 / 1 / 1 份全零特征菜单；字符表示也未完全解决词汇覆盖问题。全零不等于空菜单，它可能意味着训练词表无法覆盖该菜单的文字。

## 6 轻量未见地点名称分析

正式、经人工实体解析的机构独立训练/测试未开展。为不拖慢核心实验，本轮只使用已经冻结模型的同一批 test 预测，按地点做描述性子集分析：对 location 进行 Unicode、大小写与标点归一；未见指该名称未在最终 13,551 份开发菜单中出现。未知/未给出机构的名称单列，不从核心训练或测试删除。

| model_id | subset | n | accuracy | macro_f1 | balanced_accuracy |
| --- | --- | --- | --- | --- | --- |
| B0 | unseen_normalized_location | 1023 | 0.3568 | 0.0877 | 0.1667 |
| B0 | seen_normalized_location | 2324 | 0.4488 | 0.1033 | 0.1667 |
| M1 | unseen_normalized_location | 1023 | 0.6755 | 0.6511 | 0.6635 |
| M1 | seen_normalized_location | 2324 | 0.8679 | 0.8150 | 0.8170 |
| M2 | unseen_normalized_location | 1023 | 0.6608 | 0.6327 | 0.6508 |
| M2 | seen_normalized_location | 2324 | 0.8619 | 0.8183 | 0.8311 |
| M3 | unseen_normalized_location | 1023 | 0.6657 | 0.6392 | 0.6483 |
| M3 | seen_normalized_location | 2324 | 0.8679 | 0.8170 | 0.8174 |

已见/未见名称子集覆盖六类；另有 42 份未知名称菜单，只覆盖四类，因此其六类 Macro-F1 与 balanced accuracy 在 validated 表和 handoff 中留空，仅保留 accuracy/support。首次评价保存的 raw 子集表保留供审计，不能拿其不完整类别指标与六类主结果比较。

该分析只说明字面名称层面的分布差异，不是严格 Unseen-Institution Evaluation：机构别名、不同船只与运营主体、更名、分店都未人工归一；而且各子集类别组成不同。同一机构可能以不同名称进入两侧。**不能把差距全部解释为机构记忆，也不能声称已测得完全新餐厅的泛化准确率。** 本轮没有为这个扩展改变主划分、做额外调参或重训。

## 7 资源与复现

| model_id | feature_count | feature_fit_seconds | classifier_fit_seconds | transform_predict_seconds | model_mib |
| --- | --- | --- | --- | --- | --- |
| B0 | 0 | — | 0.0065 | 0.0001 | 0.0006 |
| M1 | 17197 | 1.4575 | 0.2763 | 0.3475 | 0.8803 |
| M2 | 17197 | 1.4575 | 2.1745 | 0.3444 | 0.9374 |
| M3 | 84191 | 12.3031 | 5.8220 | 3.2826 | 3.9097 |

时间单位为秒，模型大小为 MiB。M1/M2 共用一次词特征构建，表中重复列出的特征耗时不能相加当作实际总耗时；classifier_fit_seconds 为各学习分类器本身拟合时间。B0 的最终计时包含小模型序列化。预测计时包含 transform，学习系统还包含前 20 条 pipeline 一致性复核，不是严格微基准。

字符特征更多、提取与预测明显更慢，本轮分数没有抵消这部分成本。所记录 RSS 是特定检查点的进程内存，**不是峰值内存测量**，不能把它称作峰值显存或训练最大内存。

实际环境：Python 3.13.1；{'numpy': '1.26.4', 'pandas': '2.2.2', 'scipy': '1.15.1', 'sklearn': '1.6.1', 'joblib': '1.4.2'}；24 逻辑 CPU，15.7 GiB 物理内存；没有使用 GPU。完整平台、解释器、BLAS 线程信息在 `environment.json` 与 `threadpools_*.json`。原数据未修改，旧文件哈希校核由 verify.py 完成。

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
