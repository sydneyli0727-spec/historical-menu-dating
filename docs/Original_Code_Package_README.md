# DS4023 | Historical Restaurant Menu Dating

**Implementation code for the final six-period NYPL menu classification experiment.** Start with `run_project.py`. The package contains four raw CSVs, the frozen inputs and split, eight original Round 3 modules, four trained models, their evaluation records, and the data exploration and report-figure scripts. No original machine paths or external files are needed for these commands.

## Run from the extracted folder

Use 64-bit Python 3.12 and install `requirements.txt` in a separate virtual environment (preferably **outside** the project folder). Installation needs internet; the data and subsequent steps work offline.

```text
python -m pip install -r requirements.txt
python run_project.py check
python run_project.py predict
python run_project.py figures
python run_project.py prepare
python run_project.py train --run-dir runs/reproduction_01
```

| Command | What it does |
| --- | --- |
| `check` | Checks the shipped file hashes and model weights, then recomputes 12 test scores from the saved menu predictions. Run before editing shipped files. |
| `predict [path] [--model M1]` | Predicts one menu from a UTF-8 file, one dish per line. With no arguments it uses the included real menu and validation-selected M2. |
| `figures` | Rebuilds 5 EDA figures, 6 model/case figures and 6 individual case cards, then 9 main report figures and 3 supplementary figures. The appendix plots are data-based redraws, not copies of the Word images. See `generated/visualization/index.html` and `generated/report_figures/`. |
| `prepare` | Rejoins Menu, MenuPage, MenuItem and Dish; validates normalized text, six labels and all 15 columns against the archived model input. Replays the grouped split and compares each ID. Writes audit copies under `generated/data/`; it does not overwrite the frozen files. |
| `train --run-dir runs/reproduction_01` | Runs grouped training CV, validation selection, final refit, test evaluation, result export and the original verifier. Use a **new** run name each time. Figures use the historical test results under `runs/main` so a new run never changes the report. |

## Code map | 每个脚本做什么

| File | Purpose / 用途 |
| --- | --- |
| `run_project.py` | 统一命令入口 |
| `verify_submission.py` | 对提交副本做只读检查；核对文件和模型哈希、数据划分和结果 |
| `data_preparation/rebuild_menu_dataset.py` | 从四张原始表重建菜单文本、标签与重复组；逐字段比对 |
| `data_preparation/rebuild_grouped_split.py` | 按两层分组折重新生成训练、验证、测试名单 |
| `model/experiments/round3/code/common.py` | 词和字符 TF-IDF、分类器、指标、读写等公用函数 |
| `…/code/freeze.py` | 冻结配置、输入、划分和交叉验证折，检查跨集合重复 |
| `…/code/train.py` | 训练 B0 多数类、M1 词 SVM、M2 词逻辑回归、M3 字符 SVM；验证选型和最终重训 |
| `…/code/evaluate.py` | 在固定测试集预测，导出逐类成绩、混淆矩阵、特征与错误分析 |
| `…/code/report.py` | 整理实验诊断及供图表使用的汇总 CSV |
| `…/code/predict.py` | 载入已训练模型，预测一份新菜单 |
| `…/code/verify.py` | 验证一次新实验的训练、选择、评估顺序和结果 |
| `…/code/run_all.py` | 在新目录依次执行完整建模流程 |
| `visualization/build_eda_and_model_figures.py` | A 部分：统计菜名频率、词汇变化、长度，绘制全部任务图和六份案例卡 |
| `visualization/build_report_figures.py` | 报告版：用同一批结果生成正文与附录图 |

`FILE_INDEX.csv` indexes each distributed file except the index itself, with its path, role, byte count and SHA-256. `model/experiments/round3/runs/main/` holds original artifacts; `visualization/inputs/` contains the saved EDA summaries and six representative menus. A new run writes its own evidence under the chosen run name.

## Provenance and reproduction boundary

Dataset: [NYPL, What's on the Menu? (2021-08-01 snapshot)](https://s3.amazonaws.com/menusdata.nypl.org/gzips/2021_08_01_07_01_17_data.tgz). The raw-table checksums are in `model/data/raw/download_manifest.json`. Menu date defines the target; only normalized dish-name text enters the learning models.

The eight final model modules are the original team files. The two data-replay scripts were added for this distribution. Historical Round 1 development scripts were not supplied. In particular, the original MinHash candidate search is not rerun: the implementation reuses its archived duplicate-edge ledger to reconstruct groups. The archived split and compressed training input are intentionally preserved byte-for-byte for the original model's hash checks. Use `check` for the distributed historical snapshot and `train` for a fresh run; the team's historical `verify.py` for `runs/main` expects additional files from the original workspace.

Interpretation: M2 is validation-preselected; M1 has the highest observed legacy-test Macro-F1 (78.58%). The legacy test was previously examined. This package reproduces the reported final experiment; it is not a new independent test.

课程要求报告写明数据集和实现代码的链接及说明。上传后，在报告 Project resources 中填写老师可以访问的实际代码链接。
