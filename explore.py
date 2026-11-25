import pandas as pd

df = pd.read_csv("training_data/train.csv")
print(df.shape)
print(df.isna().sum().sort_values(ascending=False).head(8))
print(df["hours_spent"].describe())
print(df["hours_bucket"].value_counts())
print(df.select_dtypes("object").nunique().sort_values(ascending=False))
