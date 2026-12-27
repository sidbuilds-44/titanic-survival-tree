# Titanic Survival Prediction (Pruned Decision Tree)

A binary classification project using `scikit-learn`'s `DecisionTreeClassifier` on the Seaborn **Titanic** dataset to predict passenger survival (`survived`), with preprocessing, cost-complexity pruning (`ccp_alpha`), and pre-pruning comparisons to reduce overfitting.

## Dataset
- **Source:** Seaborn `titanic` dataset (`sns.load_dataset("titanic")`)
- **Target:** `survived` (`0` = Not Survived, `1` = Survived)
- **Features used:** `pclass`, `sex`, `fare`, `embarked`, `age`, `class`, `alone`

## Preprocessing
- **Missing values:** Imputed `age` with the median (`SimpleImputer(strategy="median")`) and `embarked` with the most frequent value (`SimpleImputer(strategy="most_frequent")`).
- **Encoding:** Encoded categorical columns (`sex`, `embarked`, `class`, `alone`) using `LabelEncoder`.
- **Train/Test split:** Stratified `70/30` split (`test_size=0.3, random_state=42`).

## Modeling & Pruning
- **Baseline:** Unpruned `DecisionTreeClassifier` to observe overfitting/tree depth.
- **Post-pruning (Cost-Complexity Pruning):** Computed the pruning path via `cost_complexity_pruning_path`, plotted train vs. test accuracy across `ccp_alpha`, and selected `best_alpha` using 5-fold cross-validation (`cross_val_score`).
- **Pre-pruning (Alternative):** Compared `max_depth` values with `min_samples_leaf=5`.
- **Evaluation & Visualization:** Confusion matrix, classification report, accuracy curves, and `plot_tree` diagram of the pruned model.

## Project Structure
```text
├── notebooks/
│   └── titanic_decision_tree_pruning.ipynb
├── src/
│   └── train_tree.py          # Optional script version
├── outputs/
│   ├── pruning_curve.png
│   └── pruned_tree.png
├── requirements.txt
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt
```

```bash
python src/train_tree.py
```

## Notes
- `pclass` and `class` carry overlapping information; one-hot encoding or dropping one is worth testing in future iterations.
- For linear or ensemble comparisons, try `RandomForestClassifier` or `LogisticRegression` as baselines.
