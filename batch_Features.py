# batch_Features.py - diagnostic + robust saver
import os, sys, glob, cv2, pickle
import numpy as np
from fastreid.config import get_cfg

HERE = os.path.dirname(os.path.abspath(__file__))   # fast-reid folder
CFG_FILE = os.path.join(HERE, "configs", "VeRi", "sbs_R50-ibn.yml")
WEIGHTS = os.path.join(HERE, "veri_sbs_R50-ibn.pth")
INPUT_GLOB = os.path.normpath(os.path.join(HERE, "..", "downloads", "*.jpeg"))
OUT_DIR = os.path.join(HERE, "features_out")
DEVICE = "cpu"

# ensure demo imports work
DEMO_DIR = os.path.join(HERE, "demo")
if DEMO_DIR not in sys.path:
    sys.path.insert(0, DEMO_DIR)
import predictor  # demo/predictor.py

# pick the predictor class
PredictorClass = None
for candidate in ("FeatureExtractionDemo", "VisualizationDemo", "DefaultPredictor"):
    if hasattr(predictor, candidate):
        PredictorClass = getattr(predictor, candidate)
        break
if PredictorClass is None:
    raise RuntimeError("No known predictor class found in demo/predictor.py")

# build cfg and instantiate predictor
cfg = get_cfg()
cfg.merge_from_file(CFG_FILE)
cfg.merge_from_list(["MODEL.WEIGHTS", WEIGHTS, "MODEL.DEVICE", DEVICE])
cfg.freeze()
demo = PredictorClass(cfg)

os.makedirs(OUT_DIR, exist_ok=True)

files = glob.glob(INPUT_GLOB)
print(f"Found {len(files)} files matching: {INPUT_GLOB}")
if len(files) == 0:
    raise SystemExit("No files found. Fix INPUT_GLOB.")

# helper that tries many common places for features inside outputs:
def extract_features_from_outputs(outputs):
    # 1) if dict, common keys
    if isinstance(outputs, dict):
        for k in ("features", "feat", "feature", "embeddings", "embedding", "pred_features"):
            if k in outputs:
                return outputs[k]
        # sometimes nested: outputs['instances'] or outputs['predictions']
        for container in ("instances", "predictions", "results", "outputs"):
            if container in outputs and isinstance(outputs[container], dict):
                for k in ("features", "feat", "feature", "embedding"):
                    if k in outputs[container]:
                        return outputs[container][k]
            # or a list/tuple under that name
            if container in outputs and isinstance(outputs[container], (list, tuple)):
                for item in outputs[container]:
                    if isinstance(item, dict):
                        for k in ("features", "feat", "feature", "embedding"):
                            if k in item:
                                return item[k]
    # 2) if list/tuple, check each element
    if isinstance(outputs, (list, tuple)):
        for elem in outputs:
            # element might be a numpy array or torch tensor
            if isinstance(elem, (np.ndarray, list)):
                return np.asarray(elem)
            try:
                import torch
                if isinstance(elem, torch.Tensor):
                    return elem.cpu().numpy()
            except Exception:
                pass
            if isinstance(elem, dict):
                f = extract_features_from_outputs(elem)
                if f is not None:
                    return f
    # 3) torch tensor
    try:
        import torch
        if isinstance(outputs, torch.Tensor):
            return outputs.cpu().numpy()
    except Exception:
        pass
    return None

# Process files but first inspect the first successful outputs object
first_outputs_saved = False
for i, path in enumerate(files):
    img = cv2.imread(path)
    if img is None:
        print("SKIP - cannot read:", path)
        continue
    try:
        outputs = demo.run_on_image(img)
    except Exception as e:
        print("ERROR running on", path, "->", e)
        continue

    # Try to extract features using heuristics
    features = extract_features_from_outputs(outputs)

    # On the very first non-empty outputs, save a debug copy and print summary to help us adapt
    if not first_outputs_saved:
        print("=== DEBUG: Summary of 'outputs' from first processed image ===")
        print("Type:", type(outputs))
        if isinstance(outputs, dict):
            print("Keys:", list(outputs.keys()))
            # print small shapes where possible
            for k, v in outputs.items():
                try:
                    import torch
                    if isinstance(v, torch.Tensor):
                        print(f" - {k}: torch.Tensor, shape={tuple(v.shape)}")
                    elif isinstance(v, np.ndarray):
                        print(f" - {k}: np.ndarray, shape={v.shape}")
                    elif isinstance(v, (list, tuple)):
                        print(f" - {k}: list/tuple, len={len(v)}")
                    else:
                        print(f" - {k}: {type(v)}")
                except Exception:
                    print(f" - {k}: {type(v)}")
        elif isinstance(outputs, (list, tuple)):
            print("Length:", len(outputs))
            for idx, e in enumerate(outputs):
                print(f" - elem[{idx}] type={type(e)}")
                try:
                    import torch
                    if isinstance(e, torch.Tensor):
                        print("    shape:", tuple(e.shape))
                    elif isinstance(e, np.ndarray):
                        print("    shape:", e.shape)
                except Exception:
                    pass
        else:
            print("Outputs repr:", repr(outputs)[:1000])

        # save full outputs for offline inspection
        dbg_path = os.path.join(OUT_DIR, "debug_first_output.pkl")
        try:
            with open(dbg_path, "wb") as fh:
                pickle.dump(outputs, fh)
            print("Saved debug object to:", dbg_path)
        except Exception as e:
            print("Failed to pickle outputs:", e)
        first_outputs_saved = True

    base = os.path.splitext(os.path.basename(path))[0]
    if features is not None:
        # convert torch to numpy if needed
        try:
            import torch
            if isinstance(features, torch.Tensor):
                features = features.cpu().numpy()
        except Exception:
            pass
        arr = np.asarray(features)
        outpath = os.path.join(OUT_DIR, base + ".npy")
        np.save(outpath, arr)
        print("Saved features:", outpath)
    else:
        print("No features saved for", path)

print("DONE. If no features were found, open features_out/debug_first_output.pkl and paste its structure here (or paste the printed summary above).")
