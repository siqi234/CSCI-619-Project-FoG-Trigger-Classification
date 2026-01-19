import pandas as pd

CSV1 = "unlabel_pool/finetune_dataset.csv"
CSV2 = "aqc_scores/top15_for_annotation_round4.csv"
OUT  = "unlabel_pool/finetune_dataset.csv"

df1 = pd.read_csv(CSV1)
df2 = pd.read_csv(CSV2)

# Stack them (same columns)
merged = pd.concat([df1, df2], ignore_index=True)

merged.to_csv(OUT, index=False)
print(f"Merged {CSV1} and {CSV2} into {OUT}")
print(f"Total rows: {len(merged)}")
