"""Traditional classifiers for pretrained deep-feature representations."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def create_classifier(classifier_name="svm", **kwargs):
    name = classifier_name.lower()
    if name == "svm":
        kwargs.setdefault("probability", True)
        kwargs.setdefault("random_state", 42)
        kwargs.setdefault("class_weight", "balanced")
        return make_pipeline(StandardScaler(), SVC(**kwargs))
    if name in {"logistic", "logistic_regression", "lr"}:
        kwargs.setdefault("max_iter", 2000)
        kwargs.setdefault("random_state", 42)
        kwargs.setdefault("class_weight", "balanced")
        return make_pipeline(StandardScaler(), LogisticRegression(**kwargs))
    if name in {"random_forest", "rf"}:
        kwargs.setdefault("n_estimators", 300)
        kwargs.setdefault("random_state", 42)
        kwargs.setdefault("class_weight", "balanced_subsample")
        kwargs.setdefault("n_jobs", -1)
        return RandomForestClassifier(**kwargs)
    raise ValueError(f"Unsupported classifier: {classifier_name}")


def train_classifier(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model


def predict_classifier(model, X, threshold=None):
    """Return predicted labels and P(Person); class 1 is always the positive class."""
    if not hasattr(model, "predict_proba"):
        raise TypeError("The selected classifier must implement predict_proba().")
    probabilities = model.predict_proba(X)
    positive = np.flatnonzero(model.classes_ == 1)
    if len(positive) != 1:
        raise ValueError("Positive class 1 was not found in the fitted classifier.")
    probability_person = probabilities[:, positive[0]]
    predictions = (probability_person >= threshold).astype(int) if threshold is not None else model.predict(X)
    return {
        "predictions": np.asarray(predictions, dtype=np.int64),
        "probability_person": probability_person,
        "probability_no_person": 1.0 - probability_person,
    }
