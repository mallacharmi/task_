import pandas as pd
import glob

print("Calculating correlations from hourly files...")

files = glob.glob("leh_ERA5_hourly_*.csv")

features = ['t2m','d2m','sp','u10','v10','tcwv']
target = 'tp'

# store sums for correlation calculation
sum_xy = {f:0 for f in features}
sum_x = {f:0 for f in features}
sum_y = 0
sum_x2 = {f:0 for f in features}
sum_y2 = 0
n = 0

for file in files:
    print("Processing:", file)
    
    df = pd.read_csv(file, usecols=[target] + features)

    df = df.dropna()

    y = df[target]

    sum_y += y.sum()
    sum_y2 += (y**2).sum()
    
    for f in features:
        x = df[f]
        sum_xy[f] += (x*y).sum()
        sum_x[f] += x.sum()
        sum_x2[f] += (x**2).sum()

    n += len(df)

print("\nCorrelation with rainfall (tp):\n")

for f in features:
    numerator = n*sum_xy[f] - sum_x[f]*sum_y
    denominator = ((n*sum_x2[f] - sum_x[f]**2) * (n*sum_y2 - sum_y**2))**0.5
    
    corr = numerator/denominator
    print(f"{f} -> {corr}")