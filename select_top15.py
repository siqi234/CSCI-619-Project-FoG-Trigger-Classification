import pandas as pd
import math
from dataset import TRIGGER_LABELS


ROUND_NUM = 4
ACQ_CSV  = f"aqc_scores/acquisition_scores_round{ROUND_NUM}.csv"   # your scored file
OUT_CSV = f"aqc_scores/top15_for_annotation_round{ROUND_NUM}.csv"       # output list of images to label
GT_CSV = f"FoG_Detection_Dataset/FoG_Detection_Dataset/1009_Beach/train_labels.csv"

if __name__ == "__main__":

    # Load acquisition score results
    acq = pd.read_csv(ACQ_CSV)
    acq = acq.sort_values("acq_score", ascending=False)

    # Load ground-truth CSV
    gt = pd.read_csv(GT_CSV)

    # Select top 15%
    n = len(acq)*0.15
    # n = 60
    k = math.ceil(n)
    print(f"Selecting Top 15% = {k} images")

    top = acq.head(k)

    # Merge with GT labels using image_path
    merged = top.merge(gt, on="image_path", how="left")

    # Keep only the useful columns
    cols_to_keep = ["image_path"] + TRIGGER_LABELS + ['dataset_type']
    merged = merged[cols_to_keep]

    # Save output
    merged.to_csv(OUT_CSV, index=False)
    
    print(f"Saved: {OUT_CSV}")
    print("\nSample output:")
    print(merged.head())
