import pandas as pd

def data_loader(name="../data/creditcard.csv", ):
    return pd.read_csv(name)