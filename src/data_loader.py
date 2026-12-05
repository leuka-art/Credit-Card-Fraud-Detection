import pandas as pd

def data_loader(name="../creditcard.csv", ):
    return pd.read_csv(name)