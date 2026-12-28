# Machine learning tools that the agent can call
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim

DATASETS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer
}


def load_dataset_summary(dataset_name: str) -> str:
    """Loads a standard benchmark dataset and returns summary statistics."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Unknown dataset '{name}'. Options: {list(DATASETS.keys())}"})
    data = DATASETS[name]()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return json.dumps({
        "dataset": name,
        "n_samples": df.shape[0],
        "n_features": len(data.feature_names),
        "feature_names": list(data.feature_names),
        "classes": [str(c) for c in np.unique(data.target)],
        "missing_values": int(df.isnull().sum().sum())
    })


def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    """Trains a Scikit-Learn model (decision_tree, logistic_regression, random_forest)."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Dataset '{name}' not found."})
    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=test_size, random_state=42, stratify=data.target
    )
    model_type = model_type.lower().strip()
    if model_type == "decision_tree":
        clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    elif model_type == "logistic_regression":
        # Scaled inside a pipeline, otherwise it does not converge on breast_cancer
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    elif model_type == "random_forest":
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
    else:
        return json.dumps({"error": f"Unsupported model '{model_type}'. Options: decision_tree, logistic_regression, random_forest"})

    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cv_scores = cross_val_score(clf, data.data, data.target, cv=5)
    return json.dumps({
        "model": model_type,
        "dataset": name,
        "test_accuracy": round(acc, 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4)
    })


def train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01) -> str:
    """Trains a PyTorch Multilayer Perceptron on the selected classification dataset."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Dataset '{name}' not found."})
    torch.manual_seed(42)
    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-7
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_test, dtype=torch.float32)
    y_val_t = torch.tensor(y_test, dtype=torch.long)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, len(np.unique(data.target)))
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        if not torch.isfinite(loss):
            raise ValueError(f"Loss became NaN at epoch {epoch + 1} with lr={lr}. Use a smaller lr, such as 0.01")
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        test_preds = torch.argmax(model(X_val_t), dim=1)
        acc = (test_preds == y_val_t).float().mean().item()
    return json.dumps({
        "framework": "PyTorch",
        "model": "pytorch_mlp",
        "dataset": name,
        "hidden_dim": hidden_dim,
        "epochs": epochs,
        "final_loss": round(float(loss.item()), 4),
        "test_accuracy": round(acc, 4)
    })


def tune_hyperparameters(dataset_name: str, model_type: str) -> str:
    """Tunes an SVC or a Decision Tree with 5-fold GridSearchCV."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Dataset '{name}' not found. Options: {list(DATASETS.keys())}"})
    data = DATASETS[name]()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )

    model_type = model_type.lower().strip()
    if model_type == "svc":
        # SVC depends on distances, so the features are scaled first.
        model = make_pipeline(StandardScaler(), SVC())
        param_grid = {
            "svc__kernel": ["linear", "rbf"],
            "svc__C": [0.1, 1, 10],
            "svc__gamma": ["scale", 0.01, 0.1]
        }
    elif model_type == "decision_tree":
        model = DecisionTreeClassifier(random_state=42)
        param_grid = {
            "criterion": ["gini", "entropy"],
            "max_depth": [2, 3, 4, 5, None],
            "min_samples_leaf": [1, 3, 5]
        }
    else:
        return json.dumps({"error": f"Unsupported model '{model_type}'. Options: svc, decision_tree"})

    search = GridSearchCV(model, param_grid, cv=5)
    search.fit(X_train, y_train)
    return json.dumps({
        "model": model_type,
        "dataset": name,
        "best_params": search.best_params_,
        "cv_mean_accuracy": round(float(search.best_score_), 4),
        "cv_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
        "test_accuracy": round(float(search.score(X_test, y_test)), 4)
    })


def reduce_features(dataset_name: str, method: str = "pca", n_features: int = 5) -> str:
    """Reduces the features with PCA or sequential feature selection (sfs), then
    compares Logistic Regression on the reduced features and on all features."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Dataset '{name}' not found. Options: {list(DATASETS.keys())}"})
    data = DATASETS[name]()
    X, y = data.data, data.target
    if not 1 <= n_features < X.shape[1]:
        raise ValueError(f"n_features must be from 1 to {X.shape[1] - 1} for {name}, got {n_features}")

    method = method.lower().strip()
    if method == "pca":
        reducer = PCA(n_components=n_features, random_state=42)
    elif method == "sfs":
        reducer = SequentialFeatureSelector(
            LogisticRegression(max_iter=1000), n_features_to_select=n_features, cv=3
        )
    else:
        return json.dumps({"error": f"Unsupported method '{method}'. Options: pca, sfs"})

    all_features = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    reduced = make_pipeline(StandardScaler(), reducer, LogisticRegression(max_iter=1000))
    base_scores = cross_val_score(all_features, X, y, cv=5)
    scores = cross_val_score(reduced, X, y, cv=5)

    # Same 80/20 split as the other tools, so the test accuracies can be compared
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    test_acc = reduced.fit(X_train, y_train).score(X_test, y_test)

    result = {
        "model": f"logistic_regression_with_{method}",
        "dataset": name,
        "original_features": X.shape[1],
        "reduced_features": n_features,
        "cv_mean_accuracy_all_features": round(float(base_scores.mean()), 4),
        "cv_mean_accuracy": round(float(scores.mean()), 4),
        "cv_std": round(float(scores.std()), 4),
        "test_accuracy": round(float(test_acc), 4)
    }
    fitted = reduced.fit(X, y)[1]
    if method == "pca":
        result["explained_variance"] = round(float(fitted.explained_variance_ratio_.sum()), 4)
    else:
        result["selected_features"] = [str(f) for f in np.array(data.feature_names)[fitted.get_support()]]
    return json.dumps(result)


class RegularizedMLP(nn.Module):
    """Two hidden layers, each with BatchNorm, ReLU and Dropout."""

    def __init__(self, n_inputs, hidden_dim, n_classes, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes)
        )

    def forward(self, x):
        return self.layers(x)


def train_regularized_mlp(dataset_name: str, hidden_dim: int = 64, dropout: float = 0.3,
                          epochs: int = 100, lr: float = 0.01, scheduler: str = "step") -> str:
    """Trains a PyTorch MLP with Dropout, BatchNorm1d and a learning rate scheduler."""
    name = dataset_name.lower().strip()
    if name not in DATASETS:
        return json.dumps({"error": f"Dataset '{name}' not found. Options: {list(DATASETS.keys())}"})
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = DATASETS[name]()

    # 60% train, 20% validation, 20% test
    X_rest, X_test, y_rest, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, random_state=42, stratify=y_rest
    )
    scaler = StandardScaler().fit(X_train)

    def to_tensors(X, y):
        return (torch.tensor(scaler.transform(X), dtype=torch.float32).to(device),
                torch.tensor(y, dtype=torch.long).to(device))

    X_train, y_train = to_tensors(X_train, y_train)
    X_val, y_val = to_tensors(X_val, y_val)
    X_test, y_test = to_tensors(X_test, y_test)

    model = RegularizedMLP(X_train.shape[1], hidden_dim, len(np.unique(data.target)), dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    if scheduler == "step":
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    elif scheduler == "cosine":
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        raise ValueError(f"Unknown scheduler '{scheduler}'. Options: step, cosine")

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        if not torch.isfinite(loss):
            raise ValueError(f"Loss became NaN at epoch {epoch + 1} with lr={lr}. Use a smaller lr, such as 0.01")
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

    model.eval()
    with torch.no_grad():
        val_acc = (model(X_val).argmax(dim=1) == y_val).float().mean().item()
        test_acc = (model(X_test).argmax(dim=1) == y_test).float().mean().item()
    return json.dumps({
        "framework": "PyTorch",
        "model": "regularized_mlp",
        "dataset": name,
        "device": device,
        "dropout": dropout,
        "scheduler": scheduler,
        "final_lr": round(optimizer.param_groups[0]["lr"], 6),
        "final_loss": round(float(loss.item()), 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4)
    })


AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_hyperparameters": tune_hyperparameters,
    "reduce_features": reduce_features,
    "train_regularized_mlp": train_regularized_mlp
}
