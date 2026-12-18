import pandas as pd
import sys
from pathlib import Path

# Read the CSV file name from the command line (default: the dataset committed to the repo)
file_path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "data" / "synthetic_transactions_v2.csv")

if not Path(file_path).is_file():
    print(f"Error: Dataset file not found: {file_path}")
    sys.exit(1)

try:
    df = pd.read_csv(file_path)
except Exception as error:
    print(f"Error reading CSV: {error}")
    sys.exit(1)

print("\n===== DATASET OVERVIEW =====")
print("File:", file_path)
print("Shape:", df.shape)
print("Columns:", list(df.columns))

# Required columns
required_columns = [
    "transaction_id",
    "amount",
    "timestamp",
    "is_fraud",
    "channel"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    print("\nError: Required columns are missing:")
    print(missing_columns)
    sys.exit(1)

print("\n===== MISSING VALUES =====")
missing = df.isnull().sum()

missing_report = pd.DataFrame({
    "missing_count": missing,
    "missing_percentage": (missing / len(df) * 100).round(2)
})

print(missing_report)

print("\n===== DUPLICATES =====")
print("Duplicate rows:", df.duplicated().sum())
print(
    "Duplicate transaction IDs:",
    df["transaction_id"].duplicated().sum()
)
print(
    "Missing transaction IDs:",
    df["transaction_id"].isnull().sum()
)

print("\n===== FRAUD DISTRIBUTION =====")

fraud = pd.to_numeric(df["is_fraud"], errors="coerce")

print("Fraud counts:")
print(fraud.value_counts(dropna=False))

valid_fraud = fraud.dropna()
valid_labels = valid_fraud.isin([0, 1])

print("Invalid fraud labels:", (~valid_labels).sum())

if valid_labels.all() and len(valid_fraud) > 0:
    print(
        "Fraud percentage:",
        round(valid_fraud.mean() * 100, 2),
        "%"
    )
else:
    print("Fraud percentage unavailable: check fraud labels.")

print("\n===== AMOUNT VALIDATION =====")

amount = pd.to_numeric(df["amount"], errors="coerce")

print("Missing or non-numeric amounts:", amount.isna().sum())
print("Zero or negative amounts:", (amount <= 0).sum())

print("\n===== TIMESTAMP VALIDATION =====")

timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
valid_timestamps = timestamps.dropna()

print("Invalid timestamps:", timestamps.isna().sum())

if len(valid_timestamps) > 0:
    print(
        "Chronological:",
        valid_timestamps.is_monotonic_increasing
    )
    print("First transaction:", valid_timestamps.min())
    print("Last transaction:", valid_timestamps.max())
else:
    print("No valid timestamps found.")

print("\n===== TRANSACTIONS BY CHANNEL =====")

print(pd.crosstab(
    df["channel"],
    fraud,
    dropna=False
))

print("\n===== FRAUD RATE BY CHANNEL =====")

channel_stats = pd.DataFrame({
    "channel": df["channel"],
    "is_fraud": fraud
}).groupby("channel", dropna=False)["is_fraud"].agg(
    total_transactions="count",
    fraud_transactions="sum",
    fraud_rate="mean"
)

channel_stats["fraud_rate"] *= 100

print(channel_stats.round(2))

print("\n===== AUDIT COMPLETE =====")