from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def logistic_regression(max_iter, random_state):
    return Pipeline(
        [('scaler', StandardScaler),
         ('classifier', LogisticRegression(
            max_iter=max_iter, random_state=random_state
            ))]
        )


def decision_tree(random_state):
    return DecisionTreeClassifier(random_state=random_state)


def random_forest(n_estimators, random_state):
    return RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
