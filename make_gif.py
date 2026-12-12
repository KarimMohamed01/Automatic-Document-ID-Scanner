"""
Make the README demo GIF from the debug images of one scanned photo.

    python scanner.py photos --debug          # creates output/debug/
    python make_gif.py IMG_0484               # -> demo.gif
    python make_gif.py IMG_0484 -o docs/demo.gif --height 480
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image

STAGES = [
    ("3_corners", "1. Photo + detected page corners"),
    ("1_textremoved", "2. Text removed (morphological closing)"),
    ("2_edges", "3. Canny edges of the page"),
    ("4_warped", "4. Homography + warpPerspective"),
    ("5_final", "5. Adaptive threshold = scan"),
]


def frame(path, caption, height):
    img = cv2.imread(path)
    img = cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height),
                     interpolation=cv2.INTER_AREA)
    bar = np.full((40, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, caption, (10, 27), cv2.FONT_HERSHEY_SIMPLEX,
                min(0.7, img.shape[1] / 700), (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="photo name without extension, e.g. IMG_0484")
    ap.add_argument("--debug-dir", default="output/debug")
    ap.add_argument("-o", "--out", default="demo.gif")
    ap.add_argument("--height", type=int, default=480)
    a = ap.parse_args()

    frames = []
    for key, caption in STAGES:
        p = os.path.join(a.debug_dir, f"{a.name}_{key}.jpg")
        if os.path.exists(p):
            frames.append(frame(p, caption, a.height))
    if not frames:
        raise SystemExit(f"No debug images for {a.name} in {a.debug_dir} (run scanner.py --debug first)")
    w = max(f.shape[1] for f in frames)       # pad to a common width
    frames = [cv2.copyMakeBorder(f, 0, 0, 0, w - f.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))
              for f in frames]
    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    pil[0].save(a.out, save_all=True, append_images=pil[1:], duration=1400, loop=0, optimize=True)
    print(f"{a.out}: {len(pil)} frames, {os.path.getsize(a.out) // 1024} KB")


if __name__ == "__main__":
    main()
