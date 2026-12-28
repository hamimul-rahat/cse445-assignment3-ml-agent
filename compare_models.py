# Paired t-test on the 5 cross-validation folds (for the report)
from scipy.stats import ttest_rel
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from ml_tools import DATASETS

MODELS = {
    "decision_tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "random_forest": RandomForestClassifier(n_estimators=50, random_state=42),
}

for name in ["wine", "breast_cancer"]:
    data = DATASETS[name]()
    print(f"\n{name}")
    folds = {}
    for model_name, model in MODELS.items():
        folds[model_name] = cross_val_score(model, data.data, data.target, cv=5)
        print(f"  {model_name}: folds {folds[model_name].round(4)}, "
              f"mean {folds[model_name].mean():.4f}, std {folds[model_name].std():.4f}")
    for other in ["random_forest", "decision_tree"]:
        t, p = ttest_rel(folds["logistic_regression"], folds[other])
        print(f"  logistic_regression vs {other}: t = {t:.2f}, p = {p:.3f}")
