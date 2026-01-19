import pandas as pd

round_num = 5

# CSV that you want to clean
MAIN_CSV = "FoG_Detection_Dataset/FoG_Detection_Dataset/1009_Beach/train_labels.csv"   # example name
# CSV containing image_paths you want to REMOVE from the main CSV
REMOVE_CSV = f"unlabel_pool/finetune_dataset.csv"
# Output cleaned CSV
OUT_CSV = f"unlabel_pool/unlabeled_pool_cleaned_round{round_num}.csv"

# Load both
main_df   = pd.read_csv(MAIN_CSV)
remove_df = pd.read_csv(REMOVE_CSV)

# Convert paths to set for fast lookup
remove_paths = set(remove_df["image_path"].tolist())

# Filter main_df by keeping rows whose path is NOT in remove_paths
cleaned_df = main_df[~main_df["image_path"].isin(remove_paths)]

# Save result
cleaned_df.to_csv(OUT_CSV, index=False)

print(f"Original rows: {len(main_df)}")
print(f"Rows to remove: {len(remove_paths)}")
print(f"Rows after cleaning: {len(cleaned_df)}")
print(f"Saved cleaned CSV to: {OUT_CSV}")
