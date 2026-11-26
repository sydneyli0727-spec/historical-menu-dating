# Round 3 模型结果交接说明

当前运行：runs/main。所有主测试行都使用相同 13,551 份训练菜单和 3,389 份测试菜单。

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

验证预选系统：M2；测试最高描述性 Macro-F1：M1。不要将这两个概念互换，也不要把第一轮 79.08% 与本轮分差全部归因于算法。

主比较已完成；没有生成展示图表、EDA 或幻灯片。CSV 为 UTF-8 BOM。
