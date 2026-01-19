import pandas as pd
import matplotlib.pyplot as plt

# 1. Read CSV
# df = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/0813_Campus/train_labels.csv')
# df1 = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/all_test.csv')
# df2 = pd.read_csv('FoG_Detection_Dataset/FoG_Detection_Dataset/all_train.csv')


# df = pd.concat([df1, df2], ignore_index=True)
df = pd.read_csv('WalkingData\selected_images_backup.csv')

# Select numeric label columns only
label_df = df.select_dtypes(include="number")

# Per-class counts
per_class = label_df.sum(axis=0)

# Number of labels per sample
labels_per_sample = label_df.sum(axis=1)
label_count = labels_per_sample.value_counts().sort_index()

# --- Create one figure with two subplots ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left plot: Per-class distribution
axes[0].bar(per_class.index, per_class.values)
axes[0].set_title("Per-Class Label Count")
axes[0].set_xlabel("Class")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis='x', rotation=45)

# Right plot: Number of labels per sample
axes[1].bar(label_count.index.astype(str), label_count.values)
axes[1].set_title("Number of Labels per Sample")
axes[1].set_xlabel("# Labels in a Sample")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.show()

print('Total samples:', len(df))