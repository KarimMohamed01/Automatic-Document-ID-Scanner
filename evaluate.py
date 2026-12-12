"""
Evaluation for the report: compares the BASELINE detector (Canny -> largest
4-sided contour -> Hough fallback) with the ROBUST detector (text removal ->
candidate quads from contours/regions/lines -> contrast scoring -> refinement).

    python evaluate.py                       # synthetic easy + hard sets
    python evaluate.py --real photos/ corners.csv   # your own labelled photos

corners.csv columns: filename,x_tl,y_tl,x_tr,y_tr,x_br,y_br,x_bl,y_bl
A photo counts as correct when the mean corner error is < 2% of the image size.
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

from scanner import compute_homography, load_image, order_corners, scan


def corner_error(pred, gt, shape):
    """mean corner distance as % of the longer image side"""
    if pred is None:
        return np.inf
    return np.linalg.norm(order_corners(pred) - order_corners(gt), axis=1).mean() / max(shape[:2]) * 100


def run_both(img, gt):
    out = {}
    for name, base in (("baseline", True), ("robust", False)):
        _, pred, method = scan(img, baseline=base)
        out[name] = (corner_error(None if method.startswith("none") else pred, gt, img.shape), method)
    return out


def report(title, rows):
    print(f"\n{title}")
    print(f"  {'':10s} {'correct':>9s} {'median err':>11s}")
    for name in ("baseline", "robust"):
        e = np.array([r[name][0] for r in rows])
        ok = (e < 2).sum()
        med = np.median(e[np.isfinite(e)]) if np.isfinite(e).any() else np.nan
        print(f"  {name:10s} {ok:4d}/{len(e):<4d} {med:9.2f} %")


def easy_set(n=20):
    from evaluate_data import make_page, make_photo
    return [make_photo(make_page(seed=i), seed=100 + i) for i in range(n)]


def hard_set(per_case=4):
    from hard_cases import CASES, hard_photo
    out = []
    for ci, (kind, fill, sh) in enumerate(CASES):
        for k in range(per_case):
            img, gt = hard_photo(1000 + ci * 10 + k, kind, fill, sh)
            out.append((img, gt, f"{kind} bg, page fills {int(fill * 100)}%"))
    return out


def check_dlt():
    src = np.array([[10, 20], [500, 40], [480, 700], [30, 650]], np.float32)
    dst = np.array([[0, 0], [400, 0], [400, 600], [0, 600]], np.float32)
    ours, cv = compute_homography(src, dst), cv2.getPerspectiveTransform(src, dst)
    print(f"DLT homography vs cv2.getPerspectiveTransform, max difference: {np.abs(ours - cv / cv[2, 2]).max():.1e}")


def real(folder, csv_path):
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            img = load_image(os.path.join(folder, row["filename"]))
            if img is None:
                print(f"[skip] {row['filename']}")
                continue
            gt = np.array([float(row[k]) for k in list(row)[1:9]]).reshape(4, 2)
            r = run_both(img, gt)
            rows.append(r)
            print(f"  {row['filename']:24s} baseline {r['baseline'][0]:6.2f}%   robust {r['robust'][0]:6.2f}%  ({r['robust'][1]})")
    report(f"Your photos ({len(rows)})", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs=2, metavar=("FOLDER", "CSV"))
    a = ap.parse_args()
    check_dlt()
    if a.real:
        real(*a.real)
    else:
        t = time.time()
        report("Synthetic EASY set (dark background)", [run_both(i, g) for i, g in easy_set()])
        hard = hard_set()
        rows = [run_both(i, g) for i, g, _ in hard]
        report("Synthetic HARD set (white table, wood, cloth, page filling the frame, shadows)", rows)
        print("\n  per case (robust):")
        cases = {}
        for (img, g, label), r in zip(hard, rows):
            cases.setdefault(label, []).append(r["robust"][0] < 2)
        for label, oks in cases.items():
            print(f"    {label:32s} {sum(oks)}/{len(oks)}")
        print(f"\n({time.time() - t:.0f}s)")
