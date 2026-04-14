import pandas as pd
import glob

print("Loading all CSV files...")

files = sorted(glob.glob("leh_ERA5_hourly_*.csv"))

df_list = []

for file in files:
    data = pd.read_csv(file)
    df_list.append(data)

df = pd.concat(df_list, ignore_index=True)

# Keep only needed columns
df = df[['valid_time','tp','t2m','d2m','sp','u10','v10','tcwv']]

# Sort by time
df = df.sort_values('valid_time')

# Remove missing values
df = df.dropna()

print("Final Shape:", df.shape)

df.to_csv("combined_data.csv", index=False)

print("✅ Combined dataset saved as combined_data.csv")