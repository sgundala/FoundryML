import pandas as pd

CSV_PATH = "data/raw/Airbnb_Open_Data.csv"

df = pd.read_csv(CSV_PATH)

print("✅ Loaded:", CSV_PATH)
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nTop 5 rows:")
print(df.head())

print("\nDtypes (top 30):")
print(df.dtypes.head(30))

print("\nMissing % (top 20):")
print((df.isna().mean().sort_values(ascending=False) * 100).head(20))

# Quick peek at likely target columns
candidates = [c for c in df.columns if "price" in c.lower() or "cost" in c.lower()]
print("\nPossible target columns:", candidates)

for c in candidates[:5]:
    print(f"\nSample values from '{c}':")
    print(df[c].head(10))
