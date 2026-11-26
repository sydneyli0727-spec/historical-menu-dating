# Visualization Guide

All chart data below reuse saved Round 3 outputs. Read CSV files as UTF-8 with BOM. Use model order B0, M1, M2, M3 and period order pre1900, 1900s, 1910s, 1920_1939, 1940_1959, 1960plus. Metrics are stored on a 0–1 scale. Label a percent conversion explicitly.

## Model performance comparison

Title “Six-Period Classification on the Legacy Test Set”. Use grouped bars or three aligned panels. X-axis is model. Y-axis is Accuracy, Macro-F1 or Balanced Accuracy. Source [model_comparison_test.csv](data/model_comparison_test.csv). Highlight M1's descriptive Macro-F1 lead and M2's balanced-accuracy result. Annotate 13,551 final training menus, 3,389 test menus and prior Round 1 test inspection. Display existing values without invented error bars.

## Per-class performance

Title “F1 by Historical Period”. X-axis is period, y-axis is F1, color is model. Source [per_class_metrics.csv](data/per_class_metrics.csv). Show support alongside each period. A heatmap is also suitable with model rows and period columns. Precision and recall can be separate panels using the same file. Highlight the pre1900/1900s difficulty and unequal period widths.

## Confusion matrices

Title “Confusion Counts — M1 Word TF-IDF + Linear SVM”, with equivalent panels for B0/M2/M3. X-axis is predicted period and y-axis is true period. Source [confusion_matrices_long.csv](data/confusion_matrices_long.csv). Filter model_id before pivoting count. Each matrix totals 3,389. Highlight 1900s→pre1900 and the reverse. If row-normalizing for display, retain raw counts in labels or an accompanying table and label the normalization.

## Coefficients and word examples

Title “Highest Positive Model Coefficients for Each Period”. Use horizontal bars, x-axis coefficient, y-axis feature, faceted by model and period. Source [top_features.csv](data/top_features.csv). Word examples from M1/M2 are easiest to read. For M3 use feature_repr to make boundary spaces visible. Compare ranks within a model/class. Coefficient scales differ across models. A coefficient measures association in a fitted classifier. class_train_documents_with_feature and class_prevalence measure occurrence in the development menus. These counts describe this collection and its sampling, rather than historical population popularity.

## Six representative menus

Title “Six Real Menus and Their Saved Predictions”. Use a compact case table or one case per discussion card. Columns can be menu_id, year, true period and four predictions. Source [selected_cases.csv](cases/selected_cases.csv) or [case_predictions_long.csv](cases/case_predictions_long.csv). Each row includes complete input text. Text files are in cases/. Case types cover correct predictions, adjacent errors, opposing model disagreements and coverage failure. Selection is purposeful. A score for these six examples would be a separate statistic and is unnecessary for the presentation.

## Complementary errors

Title “Where Word and Character SVMs Agree and Differ”. X-axis is paired outcome category, y-axis menu count. Source [paired_error_counts.csv](data/paired_error_counts.csv), filter M1/M3. Counts are 2,636 both correct, 104 only M1 correct, 94 only M3 correct and 555 both wrong. Keep cases C04/C05 alongside to illustrate both directions.

## Location-name diagnostic

Title “Accuracy by Seen versus Unseen Normalized Location Name”. X-axis is seen/unseen name, y-axis accuracy, grouped by model. Source [location_proxy_comparison.csv](data/location_proxy_comparison.csv). Supports are 2,324 seen names and 1,023 unseen names. The 42 unknown-name menus form a separate four-class subset. Their six-class Macro-F1/BA are blank. Annotate unresolved aliases, differing class composition and the distinction between string matching and entity-verified institutions.

## Findings and scans

Use [FINDINGS_EVIDENCE_EN.csv](FINDINGS_EVIDENCE_EN.csv) for five claims and their source files. Each finding includes a boundary for discussion. Existing EDA remains under Member A's responsibility. Presentation preparation must be completed before November 29, with 10 minutes presenting and 2 minutes for questions under the course brief.

[Scan-source status](cases/scan_source_status.csv) contains local page identifiers. Collection-page attempts for C01/C02 were inaccessible on 2026-11-09. No scan image has been visually matched in this handoff. Verified URL fields are blank. A should confirm collection identity, image content and credit information before using a scan. Use the real dish text while that work is pending.
