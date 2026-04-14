import pandas as pd

df = pd.read_csv("leh_ERA5_hourly_2005.csv")

print("Columns:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())

print("\nUnique time values:", df["time"].nunique())
print("Total rows:", len(df))