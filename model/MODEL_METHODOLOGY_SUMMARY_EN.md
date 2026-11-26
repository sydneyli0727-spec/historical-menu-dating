# Model Methodology Summary

The task assigns one NYPL menu to one of six historical periods using its dish-name text. B0 is Majority Classifier. M1 is Word TF-IDF + Linear SVM. M2 is Word TF-IDF + Logistic Regression. M3 is Character TF-IDF + Linear SVM.

The input contains 16,940 eligible menu records. The fixed labels are pre1900, 1900s, 1910s, 1920_1939, 1940_1959 and 1960plus. Eligible dates span 1851–2015. The configured limits are 1800–1899, 1900–1909, 1910–1919, 1920–1939, 1940–1959 and 1960–2021. The final class has observed dates ending in 2015.

Dish names were decoded, normalized, lowercased, stripped of diacritics and numeric characters, deduplicated within menus, sorted and joined with newlines. Historical dates form the target. Input features come from Dish.name. Metadata are retained for audit and descriptive analysis.

Word TF-IDF uses unigrams, min_df=3, max_features=40000, sublinear term frequency and L2 normalization. M1 and M2 share the fitted word vocabulary and IDF. Character TF-IDF uses char_wb 3–5 grams, min_df=3, max_features=100000, sublinear term frequency and L2 normalization. Final dimensions are 17,197 word features and 84,191 character features.

TF-IDF weights a term by its frequency within a menu and inverse document frequency across training menus, then normalizes the vector. Common terms receive less distinctive weight. SVM learns regularized separating hyperplanes by penalizing margin violations. Logistic Regression learns linear class scores with multinomial log loss and a softmax probability interpretation. Its output probabilities were not separately calibrated. Balanced class weights give greater training weight to less frequent classes.

LinearSVC uses L2 regularization, squared-hinge loss, one-versus-rest classification, balanced class weights and max_iter=10000. Logistic Regression uses multinomial log loss, L2 regularization, lbfgs, balanced class weights and max_iter=2000. C is the inverse regularization parameter. Each learning system searches C in {0.3,1,3}. Selected values are M1=0.3, M2=3 and M3=1. Seed is 2026.

The fixed initial split contains 10,162 training, 3,389 validation and 3,389 test menus. Three-fold StratifiedGroupKFold on the training partition isolates identified duplicate groups. Each fold fits its own TF-IDF. Mean CV Macro-F1 selects C, with smaller C breaking exact ties. The selected configurations are compared on validation. Maximum validation Macro-F1 preselects M2, with M1/M2 nearly tied. All four systems are then fitted on the same 13,551 training-plus-validation menus and evaluated on the same 3,389 legacy test menus.

The main outcome is Macro-F1, accompanied by accuracy, balanced accuracy, per-class precision/recall/F1 and confusion counts. The test had already been inspected in Round 1. Results support an exploratory comparison within the collection. Institution aliases and historical labels retain uncertainty. The location analysis uses normalized-name subsets.

Model coefficients and local linear contributions are available for interpretation. Coefficient magnitude depends on the fitted representation and classifier. Dataset prevalence and historical food popularity require different evidence.
