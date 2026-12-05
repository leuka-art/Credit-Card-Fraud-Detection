from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline as ImPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE


def logistic_regression(max_iter, random_state, class_weight=None):
    return Pipeline(
        [('scaler', StandardScaler()),
         ('classifier', LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            class_weight=class_weight
            ))]
        )


def random_forest(n_estimators, random_state, class_weight=None):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1
        )


def logistic_under(max_iter, random_state, class_weight=None):
    return ImPipeline(
        [('scaler', StandardScaler()),
         ('under_sampling', RandomUnderSampler(random_state=random_state)),
         ('classifier', LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            class_weight=class_weight
            ))]
        )


def forest_under(n_estimators, random_state, class_weight=None):
    return ImPipeline(
        [('under_sampling', RandomUnderSampler(random_state=random_state)),
         ('classifier', RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1))]
    )


def logistic_over(max_iter, random_state, class_weight=None):
    return ImPipeline(
        [('scaler', StandardScaler()),
         ('over_sampling', RandomOverSampler(random_state=random_state)),
         ('classifier', LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            class_weight=class_weight
            ))]
        )


def forest_over(n_estimators, random_state, class_weight=None):
    return ImPipeline(
        [('over_sampling', RandomOverSampler(random_state=random_state)),
         ('classifier', RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1))]
    )


def logistic_smote(max_iter, random_state, class_weight=None, k_neighbours=5):
    return ImPipeline(
        [('scaler', StandardScaler()),
         ('SMOTE', SMOTE(random_state=random_state, k_neighbors=k_neighbours)),
         ('classifier', LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            class_weight=class_weight
            ))]
        )


def forest_smote(n_estimators, random_state, class_weight=None, k_neighbours=5):
    return ImPipeline(
        [('over_sampling', SMOTE(random_state=random_state, k_neighbors=k_neighbours)),
         ('classifier', RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1))]
    )
