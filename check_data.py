import pandas as pd

df = pd.read_csv("data/cleaned_pneumonia.csv")

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nDiagnosis values:")
print(df["Diagnosis"].unique())
print(pd.crosstab(df["Cough"], df["Diagnosis"]))
print()
print(pd.crosstab(df["Fever"], df["Diagnosis"]))

print("\nFirst 5 rows:")
print(df.head())