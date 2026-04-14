import pandas as pd

print("Loading combined dataset...")

df = pd.read_csv("combined_data.csv")

# Convert time column
df['valid_time'] = pd.to_datetime(df['valid_time'])

# Sort by time
df = df.sort_values('valid_time')

# Train-test split (70-30)
train_size = int(len(df) * 0.7)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# Save
train.to_csv("train_data.csv", index=False)
test.to_csv("test_data.csv", index=False)

print("✅ Train/Test split completed")