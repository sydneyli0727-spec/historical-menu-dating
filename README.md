# Historical Menu Dating

DS4023 machine-learning group project: infer six historical periods from dish names in 16,940 NYPL menus.

## Research results

- Three learned TF-IDF systems achieve 77.97–78.58% Macro-F1 on the archived 3,389-menu test cohort, compared with 9.78% for the majority baseline.
- M2 is the original validation-selected system. Supplementary nested grouped CV places M1 and M2 near 77.45% mean Macro-F1 and reports no significant corrected Macro-F1 difference among M1–M3.
- Real menu cases connect vocabulary features, chronological ambiguity, and multilingual feature coverage to predictions.

## Repository contents

This repository contains the original implementation sources, requirements, frozen configuration and compact experiment records, including model comparisons, confusion matrices and lexical summaries. `docs/Original_Code_Package_README.md` preserves the original code-package guide. `supplementary/Supplementary_CV_Specification.txt` records the team's added robustness design and numerical summary.

## Reproduction

The complete offline snapshot is the accompanying course-submission archive **DS4023_Menu_Dating_Code(1).zip**. It includes the large original CSV tables, processed menu matrix, trained weights and complete frozen partitions. Extract that archive and run:

```sh
python -m pip install -r requirements.txt
python run_project.py check
python run_project.py predict
python run_project.py figures
python run_project.py prepare
python run_project.py train --run-dir runs/reproduction_01
```

Use a fresh run directory for training. The repository supplies the implementation and compact records; the full course archive supplies the data and model artifacts for those offline commands.

## Dataset

[NYPL What's on the Menu, snapshot August 1, 2021](https://s3.amazonaws.com/menusdata.nypl.org/gzips/2021_08_01_07_01_17_data.tgz).

The four linked tables are Menu, MenuPage, MenuItem and Dish. Menu dates supply six target periods. Normalized dish names supply the predictive input. Duplicate groups remain intact across fitting and evaluation partitions.

## Paper

The report describes data construction, interpretable word/character TF-IDF classifiers, grouped selection and evaluation, and document-level case analysis. Original archived-test results and supplementary development-data CV are reported separately.
