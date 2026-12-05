from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score, average_precision_score
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay, precision_recall_curve
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def metrics(model, X_test, y_true, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    return accuracy, precision, recall, f1, roc_auc, pr_auc


def plot_roc(models, X_test, y_test):
    fig, ax = plt.subplots(1, len(models), figsize=(7 * len(models), 7), squeeze=False)
    ax = ax.flatten()
    for ax, (name, model) in zip(ax, models.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        RocCurveDisplay.from_predictions(
            y_test,
            y_prob,
            name=name,
            ax=ax
        )
        ax.set_title(name)
    plt.tight_layout()
    plt.show()


def plot_pr_auc(models, X_test, y_test):
    fig, ax = plt.subplots(1, len(models), figsize=(7 * len(models), 7), squeeze=False)
    ax = ax.flatten()
    for ax, (name, model) in zip(ax, models.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        PrecisionRecallDisplay.from_predictions(
            y_test,
            y_prob,
            name=name,
            ax=ax
        )
        ax.set_title(name)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(models, X_test, y_test, threshold):
    fig, ax = plt.subplots(1, len(models), figsize=(7 * len(models), 7), squeeze=False)
    ax = ax.flatten()
    i = 0
    for ax, (name, model) in zip(ax, models.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold[i]).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            ax=ax
        )
        ax.set_title(name)
        i += 1
    plt.tight_layout()
    plt.show()
