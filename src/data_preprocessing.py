from sklearn.model_selection import train_test_split
from data_loader import data_loader

df = data_loader()


def data_processing(dataset=df):
    X = dataset.drop("Class")
    y = dataset["Class"]
    return X, y


def data_split(X, y, ratio=0.7, random_state=42):
    return train_test_split(X, y, ratio, random_state=random_state, stratify=y)
