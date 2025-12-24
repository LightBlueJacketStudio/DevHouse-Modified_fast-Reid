import os
import glob
import numpy as np

# Folder containing your .npy feature vectors
FEATURE_DIR = "features_out"

# Similarity threshold for MNN pairs
SIM_THRESHOLD = 0.75  # try 0.7, 0.8, etc.


def load_features(feature_dir):
    paths = sorted(glob.glob(os.path.join(feature_dir, "*.npy")))
    if len(paths) < 2:
        raise SystemExit(f"Need at least 2 feature files in {feature_dir}, found {len(paths)}")
    print(f"Found {len(paths)} feature files")
    feats = [np.load(p) for p in paths]
    feats = np.vstack(feats)  # shape (n, d)
    print("Feature matrix:", feats.shape)
    return feats, paths


def normalize_features(F):
    norms = np.linalg.norm(F, axis=1, keepdims=True) + 1e-12
    return F / norms


def compute_similarity(F):
    """
    Cosine similarity matrix, assuming F is L2-normalized.
    """
    S = F @ F.T
    # avoid self-matches
    np.fill_diagonal(S, -1e9)
    return S


def mutual_nearest_neighbors(S, threshold):
    """
    Mutual Nearest Neighbors:
      - best[i] = index of j with max similarity S[i, j]
      - keep (i, j) if:
          * best[i] == j
          * best[j] == i
          * i < j  (to avoid duplicates)
          * S[i, j] >= threshold
    Returns: list of (i, j) index pairs.
    """
    n = S.shape[0]
    best = np.argmax(S, axis=1)  # shape (n,)

    pairs = []
    for i in range(n):
        j = best[i]
        if i == j:
            continue
        # mutual + ordering + threshold
        if best[j] == i and i < j and S[i, j] >= threshold:
            pairs.append((i, j))

    return pairs


def main():
    # 1. Load and normalize features
    F_raw, paths = load_features(FEATURE_DIR)
    F = normalize_features(F_raw)

    # 2. Similarity matrix
    S = compute_similarity(F)

    # 3. MNN pairs
    pairs = mutual_nearest_neighbors(S, SIM_THRESHOLD)
    print(f"\n[MNN] Found {len(pairs)} pairs with similarity >= {SIM_THRESHOLD}")

    if pairs:
        sims = np.array([S[i, j] for (i, j) in pairs], dtype=float)
        print("  sim min / max / mean:",
              f"{sims.min():.4f} / {sims.max():.4f} / {sims.mean():.4f}")

    # 4. Save to file in the same format you used before
    out_file = "pairs_mnn.txt"
    with open(out_file, "w") as f:
        for i, j in pairs:
            f.write(f"{paths[i]}  {paths[j]}  {float(S[i, j]):.4f}\n")

    print(f"\nSaved MNN pairs to {out_file}")


if __name__ == "__main__":
    main()
