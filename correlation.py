import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("daily_final.csv")

print("Dataset Shape:", df.shape)

# Drop date column
df = df.drop(columns=["valid_time"])

# Keep only numeric columns (extra safety)
df = df.select_dtypes(include=["float64", "int64"])

# Correlation matrix
corr = df.corr()

print("\nCorrelation with Total Precipitation (tp):")
print(corr["tp"].sort_values(ascending=False))

# Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()