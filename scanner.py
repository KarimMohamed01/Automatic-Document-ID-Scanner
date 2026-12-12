"""
Project 1 - Automatic Document & ID Scanner (CSE381 Computer Vision)

Pipeline (as required by the brief):
    Canny edges -> contour / corner detection (4 page corners)
    -> homography -> warpPerspective -> adaptive threshold ("scanned" look)

Page detection (page_detector.py) is made robust for real phone photos:
    text removal (morphological closing) -> candidate quadrilaterals from
    Canny contours + brightness regions + Hough line pairs -> each scored by
    the contrast across its 4 sides -> corner hill-climbing -> sub-pixel
    line fit of each page edge. The original simple detector is kept as a
    baseline (--baseline) for the report comparison.

Stretch goals implemented:
    * Fully automatic corners (no clicks), including Hough-line intersections.
    * Batch-process a folder of photos into one searchable PDF (Tesseract).
    * Manual corners: --manual (click, on a PC) or --corners (typed, Colab).
    * iPhone .HEIC photos are read directly (pillow-heif).

Usage:
    python scanner.py image.jpg                      # scan one photo
    python scanner.py photos/ --debug                # folder, save every stage
    python scanner.py photos/ --pdf notes.pdf --ocr  # + searchable PDF
    python scanner.py photos/ --baseline -o out_base # old simple detector
    python scanner.py img.jpg --corners "x1,y1,x2,y2,x3,y3,x4,y4"
    python scanner.py img.jpg --manual               # click corners (not Colab)
"""

import argparse
import os
import sys

import cv2
import numpy as np

from page_detector import find_page

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif")
WORK_HEIGHT = 600  # detection runs on a downscaled copy for speed + robustness


# ----------------------------------------------------------------------------
# Image loading (handles iPhone HEIC + EXIF rotation)
# ----------------------------------------------------------------------------
def load_image(path):
    """Read any photo as a BGR array. OpenCV cannot open iPhone .HEIC files,
    so those go through Pillow + pillow-heif. EXIF orientation is applied so
    portrait iPhone photos are not sideways."""
    if path.lower().endswith((".heic", ".heif")):
        try:
            import pillow_heif
        except ImportError:
            sys.exit("HEIC photo found: run  pip install pillow-heif")
        pillow_heif.register_heif_opener()
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001
        return cv2.imread(path)


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def order_corners(pts):
    """Order 4 corners as top-left, top-right, bottom-right, bottom-left.
    Sort by angle around the centre (clockwise in image coordinates), then
    start at the corner with the smallest x+y. Unlike the simple x+y / y-x
    trick, this still works when the page is rotated by ~45 degrees."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0).astype(np.float32)


def output_size(corners):
    """Width/height of the rectified page = longest opposite edges."""
    tl, tr, br, bl = corners
    w = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    h = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    return int(round(w)), int(round(h))


def compute_homography(src, dst):
    """Direct Linear Transform (DLT) homography from 4+ point pairs.
    Written by hand so you can explain it in the report; the result is
    checked against cv2.getPerspectiveTransform in the self-test."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


# ----------------------------------------------------------------------------
# Step 1-2: edges + contour-based corner detection
# ----------------------------------------------------------------------------
def edge_map(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # automatic Canny thresholds from the median intensity
    med = np.median(blur)
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    edges = cv2.Canny(blur, lo, hi)
    # close small gaps in the page border
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    return edges


def find_corners_contour(edges, min_area_frac=0.2):
    """Largest 4-sided convex contour covering at least min_area_frac of image."""
    h, w = edges.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for c in contours:
        if cv2.contourArea(c) < min_area_frac * h * w:
            break
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return order_corners(approx)
        # contour is page-sized but not cleanly 4-sided: use its min-area box
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return order_corners(approx)
    return None


# ----------------------------------------------------------------------------
# Stretch: Hough-line intersection fallback
# ----------------------------------------------------------------------------
def _intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    x, y = np.linalg.solve(A, [r1, r2])
    return x, y


def find_corners_hough(edges):
    """Group strong Hough lines into ~horizontal / ~vertical, keep the two
    outermost of each, and intersect them to get the 4 page corners."""
    h, w = edges.shape
    # Run Hough only on the outline of the biggest blob, so text lines inside
    # the page and clutter in the background cannot produce false page edges.
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    outline = np.zeros_like(edges)
    cv2.polylines(outline, [hull], True, 255, 2)
    lines = cv2.HoughLines(outline, 1, np.pi / 180, threshold=int(0.15 * min(h, w)))
    if lines is None:
        return None
    lines = lines[:, 0, :]
    horiz, vert = [], []
    for rho, theta in lines:
        # theta ~ 90deg -> horizontal line, theta ~ 0/180 -> vertical line
        (horiz if abs(np.sin(theta)) > abs(np.cos(theta)) else vert).append((rho, theta))
    if len(horiz) < 2 or len(vert) < 2:
        return None

    def pos(line, axis):  # where the line crosses the image centre line
        rho, theta = line
        if axis == "y":  # y at x = w/2
            return (rho - (w / 2) * np.cos(theta)) / np.sin(theta)
        return (rho - (h / 2) * np.sin(theta)) / np.cos(theta)  # x at y = h/2

    horiz.sort(key=lambda l: pos(l, "y"))
    vert.sort(key=lambda l: pos(l, "x"))
    top, bottom, left, right = horiz[0], horiz[-1], vert[0], vert[-1]
    pts = [_intersect(top, left), _intersect(top, right),
           _intersect(bottom, right), _intersect(bottom, left)]
    if any(p is None for p in pts):
        return None
    pts = np.array(pts, dtype=np.float32)
    # sanity check: corners must be roughly inside the image
    margin = 0.1 * max(h, w)
    if (pts[:, 0] < -margin).any() or (pts[:, 0] > w + margin).any() or \
       (pts[:, 1] < -margin).any() or (pts[:, 1] > h + margin).any():
        return None
    if cv2.contourArea(pts) < 0.2 * h * w:
        return None
    return order_corners(pts)


# ----------------------------------------------------------------------------
# Manual mode (4 clicks)
# ----------------------------------------------------------------------------
def pick_corners_manually(image):
    scale = WORK_HEIGHT / image.shape[0]
    small = cv2.resize(image, None, fx=scale, fy=scale)
    pts, win = [], "Click the 4 page corners (any order) - press r to reset, q to quit"

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_click)
    while True:
        view = small.copy()
        for p in pts:
            cv2.circle(view, p, 6, (0, 0, 255), -1)
        if len(pts) > 1:
            cv2.polylines(view, [np.array(pts)], len(pts) == 4, (0, 255, 0), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k == ord("q"):
            cv2.destroyAllWindows()
            return None
        if len(pts) == 4:
            cv2.imshow(win, view)
            cv2.waitKey(400)
            break
    cv2.destroyAllWindows()
    return order_corners(np.array(pts) / scale)


# ----------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------
def detect_baseline(image):
    """Original simple method (kept for the report's baseline comparison):
    Canny on the raw image -> largest 4-sided contour -> Hough fallback."""
    scale = WORK_HEIGHT / image.shape[0]
    small = cv2.resize(image, None, fx=scale, fy=scale)
    edges = edge_map(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    c, m = find_corners_contour(edges), "contour"
    if c is None:
        c, m = find_corners_hough(edges), "hough"
    return (None if c is None else c / scale), m, edges


# Known real-world shapes (width : height in mm) -> exact aspect ratio of the scan
PAPER = {"a4": (210, 297), "id": (85.6, 53.98)}   # ISO A4 page, ISO/IEC 7810 ID-1 card
DPI = 300


def scan(image, manual=False, color=False, debug_dir=None, name="scan", corners=None,
         baseline=False, size="auto"):
    """Returns (scanned_image, corners_in_original_coords, method_used).
    Pass corners=[(x,y)x4] to skip detection (manual mode for Colab).
    baseline=True uses the original simple detector instead of the robust one."""
    given = None if corners is None else order_corners(corners)
    edges = no_text = None

    method = "manual"
    corners = given if given is not None else (pick_corners_manually(image) if manual else None)
    if corners is None and not manual:
        if baseline:
            corners, method, edges = detect_baseline(image)
        else:
            corners, info = find_page(image)
            method, edges, no_text = info["method"], info["edges"], info["no_text"]
            if corners is not None:
                method += f" ({info['score']:.0f})"
    if corners is None:
        method = "none (full frame)"
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    corners = order_corners(corners)

    W, H = output_size(corners)
    if size in PAPER:
        # Lab 7 challenge: rectify to a TRUE A4 (or ID-card) shape at 300 dpi instead of
        # guessing the size from the photo. Portrait/landscape follows the detected page.
        a, b = (v / 25.4 * DPI for v in PAPER[size])
        short, long_ = sorted((a, b))
        W, H = (int(round(short)), int(round(long_))) if H >= W else (int(round(long_)), int(round(short)))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    Hmat = compute_homography(corners, dst)
    warped = cv2.warpPerspective(image, Hmat, (W, H), flags=cv2.INTER_CUBIC)

    if color:
        result = warped
    else:
        g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        # block size ~ 1/40 of the page width, must be odd
        block = max(11, (W // 40) | 1)
        result = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, block, 10)
        result = cv2.medianBlur(result, 3)  # remove salt-and-pepper specks

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        outline = image.copy()
        cv2.polylines(outline, [corners.astype(int)], True, (0, 255, 0),
                      max(2, image.shape[1] // 300))
        H0, W0 = image.shape[:2]
        fs = max(1, W0 / 1000)
        for i, p in enumerate(corners.astype(int)):
            cv2.circle(outline, tuple(p), max(6, W0 // 120), (0, 0, 255), -1)
            # keep the label inside the picture
            lx = int(np.clip(p[0] + 10, 5, W0 - 60 * fs))
            ly = int(np.clip(p[1] + 30 * fs, 30 * fs, H0 - 10))
            cv2.putText(outline, ["TL", "TR", "BR", "BL"][i], (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 0, 0), max(2, int(2 * fs)))
        if no_text is not None:   # text removed by morphological closing
            cv2.imwrite(os.path.join(debug_dir, f"{name}_1_textremoved.jpg"), no_text)
        if edges is not None:
            cv2.imwrite(os.path.join(debug_dir, f"{name}_2_edges.jpg"), edges)
        cv2.imwrite(os.path.join(debug_dir, f"{name}_3_corners.jpg"), outline)
        cv2.imwrite(os.path.join(debug_dir, f"{name}_4_warped.jpg"), warped)
        cv2.imwrite(os.path.join(debug_dir, f"{name}_5_final.jpg"), result)

    return result, corners, method


# ----------------------------------------------------------------------------
# Batch -> PDF
# ----------------------------------------------------------------------------
def _shrink(page, max_side):
    h, w = page.shape[:2]
    f = max_side / max(h, w)
    return page if f >= 1 else cv2.resize(page, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def images_to_pdf(pages, pdf_path, ocr=False, max_side=2000, timeout=60):
    """Combine scans into one PDF. With ocr=True each page gets an invisible
    text layer (Tesseract, Arabic+English) so the PDF is searchable.
    Pages are shrunk to max_side px first: iPhone scans are ~3000x4000 and
    OCR/PNG encoding on that size is what made Colab take 10+ minutes."""
    from PIL import Image
    pil_pages = [Image.fromarray(p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2RGB))
                 for p in (_shrink(p, max_side) for p in pages)]
    if ocr:
        try:
            import io
            import time
            import pytesseract
            from pypdf import PdfReader, PdfWriter
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # much faster on Colab's 2 CPUs
            langs = "ara+eng" if "ara" in pytesseract.get_languages() else "eng"
            writer, n = PdfWriter(), len(pil_pages)
            for i, pg in enumerate(pil_pages, 1):
                t = time.time()
                try:
                    pdf_bytes = pytesseract.image_to_pdf_or_hocr(pg, extension="pdf", lang=langs,
                                                                 timeout=timeout)
                    note = f"OCR {time.time() - t:4.1f}s"
                except RuntimeError:                  # timeout -> keep page as image only
                    buf = io.BytesIO()
                    pg.convert("RGB").save(buf, format="PDF", resolution=200)
                    pdf_bytes, note = buf.getvalue(), "OCR timed out, image only"
                for p in PdfReader(io.BytesIO(pdf_bytes)).pages:
                    writer.add_page(p)
                print(f"  PDF page {i}/{n}  {note}", flush=True)
            with open(pdf_path, "wb") as f:
                writer.write(f)
            return "searchable"
        except Exception as e:  # noqa: BLE001
            print(f"[warn] OCR failed ({e}); writing an image-only PDF instead.")
    rgb = [p.convert("RGB") for p in pil_pages]
    rgb[0].save(pdf_path, save_all=True, append_images=rgb[1:], resolution=200)
    return "image-only"


def main():
    ap = argparse.ArgumentParser(description="Automatic document & ID scanner")
    ap.add_argument("input", help="an image file or a folder of images")
    ap.add_argument("-o", "--out", default="output", help="output folder")
    ap.add_argument("--manual", action="store_true", help="click the 4 corners yourself")
    ap.add_argument("--corners", help='type the 4 corners instead of clicking (works in Colab): '
                    '"x1,y1,x2,y2,x3,y3,x4,y4" in original-image pixels, any order')
    ap.add_argument("--color", action="store_true", help="keep colour (good for ID cards)")
    ap.add_argument("--size", choices=["auto", "a4", "id"], default="auto",
                    help="output shape: auto (from the photo), a4 (2480x3508 px), id (ID-1 card)")
    ap.add_argument("--pdf", help="also combine all scans into this PDF")
    ap.add_argument("--ocr", action="store_true", help="make the PDF searchable (Tesseract)")
    ap.add_argument("--baseline", action="store_true",
                    help="use the original simple detector (for the report comparison)")
    ap.add_argument("--debug", action="store_true", help="save intermediate stages")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        files = sorted(os.path.join(args.input, f) for f in os.listdir(args.input)
                       if f.lower().endswith(IMG_EXTS))
    else:
        files = [args.input]
    if not files:
        sys.exit("No images found.")

    os.makedirs(args.out, exist_ok=True)
    pages = []
    for f in files:
        img = load_image(f)
        if img is None:
            print(f"[skip] cannot read {f}")
            continue
        name = os.path.splitext(os.path.basename(f))[0]
        given = None
        if args.corners:
            given = np.array([float(v) for v in args.corners.split(",")]).reshape(4, 2)
        result, _, method = scan(img, manual=args.manual, color=args.color, corners=given, baseline=args.baseline, size=args.size,
                                 debug_dir=os.path.join(args.out, "debug") if args.debug else None,
                                 name=name)
        out_path = os.path.join(args.out, f"{name}_scan.png")
        cv2.imwrite(out_path, result)
        pages.append(result)
        print(f"{os.path.basename(f):30s} corners via {method:22s} -> {out_path}", flush=True)

    if args.pdf and pages:
        kind = images_to_pdf(pages, args.pdf, ocr=args.ocr)
        print(f"Wrote {kind} PDF with {len(pages)} page(s): {args.pdf}")


if __name__ == "__main__":
    main()
