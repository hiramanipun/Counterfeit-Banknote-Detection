import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

data = np.loadtxt("data_banknote_authentication.txt", delimiter=",")
X, y = data[:, :4], data[:, 4].astype(int)
assert data.shape == (1372, 5) and np.isfinite(data).all()
keys, g = np.unique(X, axis=0, return_inverse=True)
assert len(keys) == len(np.unique(data, axis=0)) == 1348
cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
folds = list(cv.split(X, y, groups=g))
models = {
    "Logistic": make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000)),
    "Tree": DecisionTreeClassifier(random_state=42),
    "Forest": RandomForestClassifier(n_estimators=200,
                                     random_state=42)
}
for name, model in models.items():
    score = np.full(len(y), np.nan)
    for train, test in folds:
        assert set(g[train]).isdisjoint(g[test])
        model.fit(X[train], y[train])
        score[test] = model.predict_proba(X[test])[:, 1]
    assert np.isfinite(score).all()
    limits = [0.30, 0.50, 0.70] if name == "Forest" else [0.50]
    for limit in limits:
        tn, fp, fn, tp = confusion_matrix(y, score >= limit).ravel()
        print(name, limit, tn, fp, fn, tp)
        print("Accuracy", (tn + tp) / len(y))
        print("Precision", tp / (tp + fp), "Recall", tp / (tp + fn))
        print("F1", 2 * tp / (2 * tp + fp + fn))
