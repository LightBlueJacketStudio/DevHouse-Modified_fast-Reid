# batch_Features_fixed.py - explicit feature extractor for FastReID
import os, sys, glob, cv2
import numpy as np
from fastreid.config import get_cfg

HERE = os.path.dirname(os.path.abspath(__file__))   # fast-reid folder
CFG_FILE = os.path.join(HERE, "configs", "VeRi", "sbs_R50-ibn.yml")
WEIGHTS = os.path.join(HERE, "veri_sbs_R50-ibn.pth")
INPUT_GLOB = os.path.normpath(os.path.join(HERE, "..", "crops", "*.jpg"))
OUT_DIR = os.path.join(HERE, "features_out")
DEVICE = "cpu"

# ensure demo imports work
DEMO_DIR = os.path.join(HERE, "demo")
if DEMO_DIR not in sys.path:
    sys.path.insert(0, DEMO_DIR)
import predictor  # demo/predictor.py

# --- force FeatureExtractionDemo only ---
if not hasattr(predictor, "FeatureExtractionDemo"):
    raise RuntimeError("FeatureExtractionDemo not found in demo/predictor.py")

from predictor import FeatureExtractionDemo

# build cfg and instantiate predictor
cfg = get_cfg()
cfg.merge_from_file(CFG_FILE)
cfg.merge_from_list(["MODEL.WEIGHTS", WEIGHTS, "MODEL.DEVICE", DEVICE])
cfg.freeze()
demo = FeatureExtractionDemo(cfg, parallel=False)

os.makedirs(OUT_DIR, exist_ok=True)

files = glob.glob(INPUT_GLOB)
print(f"Found {len(files)} files matching: {INPUT_GLOB}")
if len(files) == 0:
    raise SystemExit("No files found. Fix INPUT_GLOB.")

import torch

first_done = False

for i, path in enumerate(sorted(files)):
    img = cv2.imread(path)
    if img is None:
        print("SKIP - cannot read:", path)
        continue

    try:
        feats = demo.run_on_image(img)   # EXPECT: torch.Tensor or np.ndarray
    except Exception as e:
        print("ERROR running on", path, "->", e)
        continue

    # ensure tensor → numpy 1D
    if isinstance(feats, torch.Tensor):
        feats = feats.detach().cpu().numpy()

    feats = np.asarray(feats)

    # handle shapes: (D,), (1, D), (N, D) – we want one vector per image
    if feats.ndim == 2 and feats.shape[0] == 1:
        feats = feats[0]
    elif feats.ndim != 1:
        print(f"WARNING: unexpected feature shape {feats.shape} for {path}, flattening")
        feats = feats.reshape(-1)

    if not first_done:
        print("First feature shape:", feats.shape)
        print("First few values:", feats[:5])
        first_done = True

    base = os.path.splitext(os.path.basename(path))[0]
    outpath = os.path.join(OUT_DIR, base + ".npy")
    np.save(outpath, feats)
    print("Saved features:", outpath)

print("DONE.")
