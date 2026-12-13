from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

def get_models(seed=42):
    return {
        "MajorityBaseline": DummyClassifier(strategy="most_frequent"),
        "MultinomialNB": MultinomialNB(alpha=1.0),
        "LogisticRegression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=seed
        ),
        "LinearSVC": LinearSVC(
            class_weight="balanced",
            random_state=seed,
            max_iter=20000,
            tol=1e-4
        )
    }
