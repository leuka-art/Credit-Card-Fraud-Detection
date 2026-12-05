from sklearn.model_selection import train_test_split


def data_processing(dataset):
    X = dataset.drop("Class", axis=1)
    y = dataset["Class"]
    return X, y


def data_split(X, y, ratio=0.7, random_state=42):
    return train_test_split(
        X, y, train_size=ratio, random_state=random_state, stratify=y)
