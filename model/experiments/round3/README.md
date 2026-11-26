# Round 3 模型开发与实验

本目录独立保存 B0、M1、M2、M3 的新代码、冻结协议、模型和结果。只读取既有清洗数据，原数据与第一轮/第二轮文件保持不变。

实际完成的主运行在 `runs/main/`：

- [中文实验报告](runs/main/ROUND3_REPORT_ZH.md)
- [四模型最终比较 CSV](runs/main/handoff/model_comparison_test.csv)
- [供 A 使用的长表](runs/main/handoff/metrics_long_for_presentation.csv)
- [交接说明](runs/main/handoff/HANDOFF_NOTES_ZH.md)
- [完整性验证](runs/main/verification.json)

## 评价口径

沿用第一轮固定 train=10,162 / validation=3,389 / test=3,389 的重复组划分。在 train 内三折 CV 选择 C，validation 预选系统，然后所有系统统一用 train+validation=13,551 份菜单重训，最后评价相同的旧 test。Macro-F1 为主指标。

旧 test 在第一轮已经被查看；本轮将其如实标为 legacy exploratory benchmark。验证预选 M2，旧测试描述性 Macro-F1 最高为 M1；没有按测试结果改选或调参。最终训练量与第一轮不同，不能把跨轮分差全部归因于模型算法。

机构扩展只完成了“未见标准化地点名称”子集诊断。没有把名称字符串当成已核验机构 ID，也没有声称完成严格机构独立测试。未知地点子集只覆盖四类，其不可比较的六类 Macro-F1/BA 在交接表留空。

## 目录

- `protocol.json`：训练前确定的模型、特征、C 网格和选择规则。
- `code/`：freeze、train、evaluate、report、verify、predict 与统一复现入口。
- `runs/main/frozen_config.json`：该运行配置副本；有哈希校验。
- `source_manifest.json` / `split_assignments.csv` / `cv_folds.csv`：数据来源、旧文件保护哈希和实际 CV/训练/评价 ID。
- `selection/`：27 次学习系统 CV 的结果、OOF 预测、特征拟合审计、验证模型/预测及选择冻结记录。
- `models/`：四个最终模型；M1/M2/M3 为包含 TF-IDF 的 sklearn Pipeline，B0 为 DummyClassifier。
- `evaluation/`：旧测试四模型指标、逐菜单预测、每类指标、原始混淆矩阵。
- `analysis/`：错误案例、模型分歧、训练特征、局部贡献和地点诊断；raw 地点表留存审计，展示用 validated 表。
- `handoff/`：UTF-8 BOM 的模型结果 CSV，供 A 与报告成员使用，没有生成图片或 PPT。
- `environment.json` / `requirements-observed.txt`：实际运行环境及版本。
- `MODEL_FREEZE.json` / `FINAL_EVALUATION_*.json`：模型选择、重训与评价顺序证据。

以上 `runs/main/` 下的相对文件均从该目录定位。

## 复现

从项目根目录执行，创建一个新的运行目录：

```powershell
python experiments/round3/code/run_all.py --run-dir runs/reproduction_001
```

全新环境先安装 `runs/main/requirements-observed.txt`。当前实际运行使用本机 Python 3.13.1；若重新创建普通软件包环境，可使用 Python 3.11/3.12 安装记录的库版本，结果以保存环境与实际 ID 为准。未经验证不保证跨硬件浮点末位或模型文件哈希完全相同。

按阶段运行同样的复现过程：

```powershell
python experiments/round3/code/freeze.py --run-dir runs/reproduction_001
python experiments/round3/code/train.py --run-dir runs/reproduction_001 --phase select
python experiments/round3/code/train.py --run-dir runs/reproduction_001 --phase refit
python experiments/round3/code/evaluate.py --run-dir runs/reproduction_001
python experiments/round3/code/report.py --run-dir runs/reproduction_001
python experiments/round3/code/verify.py --run-dir runs/reproduction_001
```

选择任一种方式即可。默认目录为 `runs/main`，已经存在；入口拒绝覆盖既有运行、模型和重复启动最终评价。验证脚本可以重新运行，它只复核已有结果并更新本轮验证记录，不训练或改选模型。

## 预测示例

真实开发菜单的示例菜名文件由验证脚本写到 `runs/main/examples/`。每行一个菜名，CLI 对新输入应用与既有数据一致的确定性归一化：

```powershell
python experiments/round3/code/predict.py experiments/round3/runs/main/examples/menu_12463_dishes.txt
python experiments/round3/code/predict.py experiments/round3/runs/main/examples/menu_12463_dishes.txt --model M1
```

默认使用验证预选 M2，可以显式指定任一系统。输出为六时期类别，没有校准概率。不要把含日期、地点或整段菜单元数据的文本作为菜品输入。

## 实际指标

| 系统 | Accuracy | Macro-F1 | Balanced Accuracy |
| --- | --- | --- | --- |
| B0 | 0.4155 | 0.0978 | 0.1667 |
| M1 | 0.8085 | 0.7858 | 0.7933 |
| M2 | 0.7999 | 0.7816 | 0.7967 |
| M3 | 0.8055 | 0.7797 | 0.7841 |

此表为主运行旧测试结果。各类 precision/recall/F1、混淆计数、选择 C、计时与证据边界见报告和 CSV。字符模型有局部互补，本轮整体未优于词 SVM。无 Transformer、复杂集成或 bootstrap 扩展。
