from sklearn.svm import SVC


def create_classifier(classifier_name="svm", **kwargs):
    """
    Create a traditional ML classifier.

    Args:
        classifier_name: Name of the classifier.
        **kwargs: Classifier-specific hyperparameters.

    Returns:
        Initialized classifier.
    """

    if classifier_name == "svm":
        return SVC(**kwargs)

    raise ValueError(f"Unsupported classifier: {classifier_name}")


def train_classifier(model, X_train, y_train):
    """
    Train a traditional ML classifier.

    Returns:
        Trained classifier.
    """

    model.fit(X_train, y_train)

    return model


def predict(model, X):
    """
    Generate predictions using a trained classifier.

    Returns:
        Predicted labels.
    """

    return model.predict(X)