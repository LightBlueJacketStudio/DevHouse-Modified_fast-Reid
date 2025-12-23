
import torch.nn.functional as F
from fastreid.config import get_cfg
from demo.predictor import FeatureExtractionDemo  # path from repo root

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
    feat = demo.run_on_image(img_bgr)      # tensor (1, D)
    feat = F.normalize(feat)[0].cpu().numpy()  # normalize for cosine similarity
    return feat