import torch
import torch.nn.functional as F
from fastreid.config import get_cfg
from demo.predictor import FeatureExtractionDemo  # assuming fast-reid root on PYTHONPATH

def build_reid_model(
    config_file="configs/VeRi/sbs_R50-ibn.yml",
    weight_path="veri_sbs_R50-ibn.pth",
    device="cpu",
):
    cfg = get_cfg()
    cfg.merge_from_file(config_file)
    cfg.MODEL.WEIGHTS = weight_path
    cfg.MODEL.DEVICE = device
    cfg.freeze()

    demo = FeatureExtractionDemo(cfg, parallel=False)
    return demo

def extract_embedding(demo: FeatureExtractionDemo, img_bgr):
    """
    img_bgr: OpenCV-style image (H, W, 3) in BGR.
    returns: 1D numpy array (embedding)
    """
    feat = demo.run_on_image(img_bgr)  # should be a torch.Tensor of shape (1, D)
    if not isinstance(feat, torch.Tensor):
        feat = torch.as_tensor(feat)
    feat = F.normalize(feat, p=2, dim=1)  # L2 along feature dim
    return feat[0].cpu().numpy()


import numpy as np

F = features  # shape (n, d)

S = F @ F.T                     # cosine similarity between all pairs
np.fill_diagonal(S, -1e9)       # so we never match an item with itself

n = F.shape[0]
unused = set(range(n))
pairs = []

while unused:
    i = unused.pop()
    # find the most similar j among the remaining
    candidates = list(unused)
    sims = S[i, candidates]
    j = candidates[int(np.argmax(sims))]
    unused.remove(j)
    pairs.append((i, j))

print("Found pairs:", pairs)
