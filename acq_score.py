import numpy as np
import pandas as pd

# ====== CONFIG ======
ROUND_NUM  = 0
PROBS_NPY   = f"aqc_scores/unlabeled_probs_beach_round{ROUND_NUM}.npy"    # Must be SIGMOID probabilities [0..1]
META_CSV    = f"aqc_scores/unlabeled_metadata_beach_round{ROUND_NUM}.csv"   
OUT_CSV     = f"aqc_scores/acquisition_scores_round{ROUND_NUM}_0.3.csv"

EPS = 1e-8

# ====== METRIC FUNCTIONS ======
def compute_multilabel_metrics(probs_row):
    """
    Calculates uncertainty for Multi-Label Classification.
    
    probs_row: numpy array of shape (num_labels,)
               Values must be between 0 and 1 (Sigmoid outputs).
    
    Returns:
       mean_entropy: Average binary entropy across all labels.
       min_margin:   The distance of the *most uncertain* label from 0.5.
    """
    
    # 1) Clip probabilities to prevent log(0) errors
    p = np.clip(probs_row, EPS, 1 - EPS)

    # 2) Mean Binary Entropy
    # Measures overall confusion. 
    # Formula: -p*log(p) - (1-p)*log(1-p)
    # If p is near 0 or 1, entropy is Low. If p is near 0.5, entropy is High.
    binary_entropies = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    mean_entropy = np.mean(binary_entropies)

    # 3) Margin to Decision Boundary (0.5)
    # Measures the specific label the model is most unsure about.
    # We look for the prediction closest to 0.5.
    # Distance 0.0 means P=0.5 (Maximum Uncertainty).
    # Distance 0.5 means P=1.0 or P=0.0 (Maximum Certainty).
    dist_from_boundary = np.abs(p - 0.3)
    min_margin = np.min(dist_from_boundary)

    return mean_entropy, min_margin


def min_max_norm(x):
    """Normalizes a valid array to [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    xmin, xmax = x.min(), x.max()
    if xmax - xmin < 1e-12:
        return np.zeros_like(x)
    return (x - xmin) / (xmax - xmin + EPS)


# ====== MAIN ======
if __name__ == "__main__":
    print("Loading data...")
    # 1) Load data
    probs = np.load(PROBS_NPY)      # shape: (N, num_labels)
    meta  = pd.read_csv(META_CSV)   # shape: (N, ...)

    assert len(probs) == len(meta), f"Mismatch! Probs: {len(probs)}, Meta: {len(meta)}"
    
    # Safety check: Ensure data is Sigmoid (0-1) and not raw Logits (-inf to inf)
    if probs.min() < 0 or probs.max() > 1.0:
        print("WARNING: Input data contains values outside [0, 1].")
        print("Ensure you are loading Sigmoids, not raw Logits.")

    entropies = []
    margins   = []

    print("Computing uncertainty metrics...")
    # 2) Compute metrics per image
    for i in range(len(probs)):
        e, m = compute_multilabel_metrics(probs[i])
        entropies.append(e)
        margins.append(m)

    entropies = np.array(entropies)
    margins   = np.array(margins)

    # 3) Normalize & Invert

    # A) Entropy: High entropy = High uncertainty.
    # Keep as is (0 = Certain, 1 = Uncertain)
    ent_norm = min_max_norm(entropies)

    # B) Margin: Small margin (near 0.0) = High uncertainty.
    # We need to INVERT this so that 1.0 becomes the Uncertain score.
    margin_raw_norm = min_max_norm(margins)
    margin_inv_norm = 1.0 - margin_raw_norm

    # 4) Final acquisition score
    # Simple average of the two uncertainty views
    acquisition_score = (ent_norm + margin_inv_norm) / 2.0

    # 5) Attach to metadata and sort
    # We save intermediate values for debugging/analysis
    meta["mean_entropy"] = entropies
    meta["min_margin"]   = margins
    meta["acq_score"]    = acquisition_score

    # Sort descending: Highest score = Most uncertain = Label this first
    meta_sorted = meta.sort_values("acq_score", ascending=False)

    # 6) Save
    meta_sorted.to_csv(OUT_CSV, index=False)
    
    print("-" * 30)
    print(f"Done! Saved acquisition scores to: {OUT_CSV}")
    print("-" * 30)
    print("Top 5 'Most Uncertain' images to label next:")
    # Assuming 'image_path' is the column name in your CSV
    if "image_path" in meta_sorted.columns:
        print(meta_sorted[["image_path", "acq_score", "mean_entropy", "min_margin"]].head())
    else:
        print(meta_sorted.head())