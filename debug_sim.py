
import numpy as np
import glob
import os
import random

FEATURE_DIR = "features_out"

paths = sorted(glob.glob(os.path.join(FEATURE_DIR, "*.npy")))
print("Found", len(paths), "features")

features = [np.load(p) for p in paths]
features = np.vstack(features)  # (n, d)

def norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)

F = norm(features)

# 1) Same vs same
i = random.randrange(len(paths))
f = F[i]
sim_same = float(f @ f)
print("sim(same, same)           =", sim_same)

# 2) A few random pairs to see typical similarities
for trial in range(5):
    a, b = random.sample(range(len(paths)), 2)
    sim = float(F[a] @ F[b])
    print(f"sim(random {a} vs {b})    =", sim)
