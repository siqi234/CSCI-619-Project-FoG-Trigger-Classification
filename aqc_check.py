import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

# ======= Load acquisition results & probabilities =======
ROUND_NUM = 4
acq = pd.read_csv(f"aqc_scores/acquisition_scores_round{ROUND_NUM}.csv")
probs = np.load(f"aqc_scores/unlabeled_probs_beach_round{ROUND_NUM}.npy")
meta  = pd.read_csv(f"aqc_scores/unlabeled_metadata_beach_round{ROUND_NUM}.csv")

# ======= 1. Get top-K (highest acquisition score) =======
K = 30
topK = acq.iloc[K]  # first row because CSV is sorted descending

img_path = topK["image_path"]
entropy  = topK["mean_entropy"]
margin   = topK["min_margin"]
score    = topK["acq_score"]

print(f"===== TOP {K+1} MOST UNCERTAIN IMAGE =====")
print("Image Path:", img_path)
print("Acquisition Score:", score)
print("Mean Entropy:", entropy)
print("Min Margin:", margin)

# ======= 2. Get the probability vector =======
# Row index in acq corresponds to the same row in probs/meta
idx = topK.name  # index of this row in the CSV

prob_vector = probs[idx]
binary_pred = (prob_vector > 0.5).astype(int)

print("\nRaw Prediction Probabilities:", prob_vector)
print("Binary Prediction (threshold 0.5):", binary_pred)

# ======= 3. (Optional) show the image =======
img = Image.open(img_path).convert("RGB")
plt.imshow(img)
plt.title(f"Top-1 Acquisition Score\nScore={score:.4f}")
plt.axis('off')
plt.show()
