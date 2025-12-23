from ultralytics import YOLO
import cv2
import reid_matcher
import numpy as np

yolo_model = YOLO("yolov8n.pt")

def get_car_crops(img_bgr):
    results = yolo_model(img_bgr)
    crops = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls)
            if cls_id == 2:  # COCO class 2 = car
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = img_bgr[y1:y2, x1:x2]
                crops.append(crop)
    return crops


reid = reid_matcher.build_reid_model(
    config_file="configs/VeRi/sbs_R50-ibn.yml",
    weight_path="veri_sbs_R50-ibn.pth",
    device="cpu",      # or "cuda:0" if you have working NVIDIA GPU
)



entry_db = []  # list of dicts: { "id": int, "feat": np.array }

def register_entry_car(img_bgr, car_id):
    for crop in get_car_crops(img_bgr):
        feat = reid_matcher.extract_embedding(reid, crop)
        entry_db.append({"id": car_id, "feat": feat})



def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def match_exit_car(img_bgr, sim_threshold=0.7):
    best_match_id = None
    best_score = -1.0

    for crop in get_car_crops(img_bgr):
        exit_feat = reid_matcher.extract_embedding(reid, crop)

        for record in entry_db:
            score = cosine_sim(exit_feat, record["feat"])
            if score > best_score:
                best_score = score
                best_match_id = record["id"]

    if best_score >= sim_threshold:
        return best_match_id, best_score
    else:
        return None, best_score

