import os

INPUT_FILE = "pairs_mnn.txt"     # your input (npy pairs + score)
OUTPUT_FILE = "paired_urls.txt"       # where we'll write the URLs

URL_PREFIX = "https://storage.googleapis.com/camera_event/"
URL_SUFFIX = ".jpeg"

def npy_path_to_image_name(path: str) -> str:
    """
    Convert a .npy feature path like:
        features_out\\something_...__cropped.npy
    into the base name to be used in the URL:
        something_...        (without __cropped / _cropped and without .npy)
    """
    base = os.path.basename(path)           # e.g. "0b7d4..._4649__cropped.npy"
    name, _ = os.path.splitext(base)        # e.g. "0b7d4..._4649__cropped"

    # Strip trailing "__cropped" or "_cropped" if present
    for suffix in ("__cropped", "_cropped"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break

    # name might start with "tripwire_" or not; we keep it as-is
    return name

out_lines = []

with open(INPUT_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 2:
            # not enough columns, skip
            continue

        npy1, npy2 = parts[0], parts[1]

        name1 = npy_path_to_image_name(npy1)
        name2 = npy_path_to_image_name(npy2)

        url1 = f"{URL_PREFIX}{name1}{URL_SUFFIX}"
        url2 = f"{URL_PREFIX}{name2}{URL_SUFFIX}"

        # no space, just comma
        out_lines.append(f"{url1},{url2}")

with open(OUTPUT_FILE, "w") as f:
    f.write("\n".join(out_lines))

print(f"Done. Wrote {len(out_lines)} lines to {OUTPUT_FILE}")
