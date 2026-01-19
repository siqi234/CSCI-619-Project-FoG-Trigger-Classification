import pandas as pd
from contextlib import redirect_stdout

label = 'FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/labels.csv'
location = 'campus'
data_mall = pd.read_csv(label)

# ---------- open a text file and redirect all prints ----------
with open(f'label_{location}.txt', 'w', encoding='utf-8') as f, redirect_stdout(f):
    # Value counts for each label column
    print("=== Value counts per label ===")
    for col in ['floor_pattern_changes', 'tight_turn', 'dual_tasking', 'narrow_passage', 'distraction']:
        print(f"\n[{col}]")
        print(data_mall[col].value_counts(dropna=False).sort_index())

    # ----------------------------------------------------------------------
    df = data_mall.copy()

    # Identify label columns (everything except id/split columns)
    non_label = {"image_name", "dataset_type"}
    label_cols = [c for c in df.columns if c not in non_label]

    # Ensure labels are integers (0/1)
    df[label_cols] = df[label_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    # Row-wise positive count
    pos_count = df[label_cols].sum(axis=1)

    is_multilabel = pos_count > 1        # rows with multiple labels set
    is_singlelabel = pos_count == 1      # exactly one label set
    is_allzero = pos_count == 0          # no label set (negative)

    print("\n=== Overall ===")
    print(f"Total samples: {len(df)}")
    print(f"Multi-label (>1 positives): {is_multilabel.sum()}")
    print(f"Single-label (exactly 1):   {is_singlelabel.sum()}")
    print(f"All-zero (none):            {is_allzero.sum()}")

    # By split (e.g., train/test), if present
    if "dataset_type" in df.columns:
        print("\n=== By dataset_type ===")
        by_split = (
            df.assign(pos_count=pos_count)
              .groupby("dataset_type")["pos_count"]
              .value_counts()
              .unstack(fill_value=0)
              .rename(columns=lambda k: f"{k} positives")
              .sort_index()
        )
        print(by_split.to_string())

    # Show a few multi-label examples (if any)
    if is_multilabel.any():
        print("\n=== Examples of multi-label rows ===")
        print(df.loc[is_multilabel, ["image_name"] + label_cols].head(20).to_string(index=False))

    # Unique label combinations
    combo_counts = df[label_cols].astype(str).agg("-".join, axis=1).value_counts()
    print("\n=== Top label combinations (as 'fpc-tt-dt-np-dis') ===")
    print(combo_counts.head(20).to_string())

    print("\n=== Dataset type distribution ===")
    print(data_mall['dataset_type'].value_counts())


