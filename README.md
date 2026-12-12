# Automatic Document & ID Scanner

**CSE381 Computer Vision · Project 1 (Tier 1)** turns an angled phone photo of a page or ID card into a flat, clean scan, like CamScanner, using only classical computer vision (no deep learning). It finds the 4 page corners automatically, rectifies the page with a hand-written DLT homography, and gives it a "scanned" look with adaptive thresholding. It reads iPhone HEIC photos and can batch a whole folder into one searchable PDF (Arabic + English OCR).

![demo](demo.gif)

## Result

| Test set | Baseline (largest 4-sided contour) | Improved detector |
|---|---|---|
| **My 32 phone photos** (book pages on a wooden desk), page found | 17/32 | **32/32** |
| Synthetic easy set (20), correct corners | 20/20 (median error 0.14 %) | 20/20 (0.02 %) |
| Synthetic hard set (28: white table, wood, cloth, page filling the frame, shadows) | 15/28 (0.15 %) | **23/28** (0.02 %) |

Hand-written DLT homography matches `cv2.getPerspectiveTransform` to 1e-11. The 32 scans were combined into one searchable 32-page PDF in about 2 s of OCR per page.

![stages on a real photo](real_photo_stages.jpg)
*Detected corners → text removed by morphological closing → Canny edges → final scan.*

## How to run

```bash
git clone https://github.com/KarimMohamed01/Automatic-Document-ID-Scanner
cd Automatic-Document-ID-Scanner
pip install -r requirements.txt
python scanner.py photos/ --debug                           # scan a folder, save every stage to output/debug/
python scanner.py photos/ --size a4 --pdf notes.pdf --ocr   # true A4 scans + searchable PDF
python scanner.py photos/ --baseline -o out_baseline        # the simple method, for comparison
python evaluate.py                                          # baseline vs improved on synthetic photos
```

Other options: `--color` keeps colour (good for ID cards), `--size id` gives an exact ID-1 card shape, `--corners "x1,y1,...,x4,y4"` or `--manual` to set the corners yourself.
The searchable PDF also needs the Tesseract program: `apt install tesseract-ocr tesseract-ocr-ara`.

**Google Colab:** put the project zip and your photos in **My Drive / Project 1 CV**, open `Project01_Colab.ipynb`, then Run all.

## Pipeline

| # | Stage | Technique (key parameter) | Why | Lecture |
|---|---|---|---|---|
| 1 | Downscale for detection | `INTER_AREA` to 640 px (area averaging = blur, then subsample) | fast, and no aliasing | L3 |
| 2 | Remove text | morphological closing, ellipse ≈ 1/55 of image, ×2 + median 5 | letters are thin dark details. Closing erases them, the page shape stays | L2 |
| 3 | Edges | Gaussian 5×5 → Canny (median-based and fixed 20/60, 40/120 thresholds) | page outline as thin connected contours | L4 |
| 4 | Candidate pages | contours → `approxPolyDP` · Otsu/percentile "paper" masks · pairs of Hough lines in (ρ, θ) | three independent ways to propose a 4-corner page | L2, L4 |
| 5 | Pick the page | score = brightness contrast across all 4 sides (paper inside vs background outside) | a real page edge has paper on one side only. Text lines and folds don't | n/a |
| 6 | Refine corners | hill-climbing (incl. sliding along edges) → sub-pixel line fit of each edge (Huber) → intersect | accurate corners | L4 |
| 7 | Homography | hand-written DLT (8 DoF, 4 point pairs, SVD), checked against OpenCV | maps the tilted page plane to a flat rectangle | L6 |
| 8 | Warp | `warpPerspective`, bicubic; size from the photo, or exact A4 / ID-1 at 300 dpi | the rectified scan | L3, L6 |
| 9 | "Scanned" look | adaptive Gaussian threshold (block ≈ width/40) + median 3 | handles shadows that break a global threshold. Median removes salt-and-pepper specks | L2 |
| 10 | PDF | Tesseract OCR layer, pages ≤ 2000 px, 60 s timeout per page | searchable PDF (stretch goal) | n/a |

The original simple detector (Canny → largest 4-sided contour → Hough fallback) is kept as `--baseline` so the improvement can be measured.

### Stretch goals from the brief

- [x] Fully automatic corners, no clicks (including Hough-line intersections of the page edges)
- [x] Batch-process a folder of photos into one searchable PDF
- [x] Exact A4 / ID-card output size at 300 dpi (`--size a4|id`)
- [x] iPhone HEIC photos read directly

## Files

| File | What it does |
|---|---|
| `scanner.py` | CLI, image loading, DLT homography, warp, threshold, PDF, baseline detector |
| `page_detector.py` | the improved page detector |
| `evaluate.py`, `evaluate_data.py`, `hard_cases.py` | evaluation with synthetic ground truth (and `--real` for labelled photos) |
| `make_gif.py` | builds the demo GIF from the debug images |
| `Project01_Colab.ipynb` | step-by-step Colab notebook |
| `REPORT_NOTES.md` | failure analysis, design answer, likely viva questions |

## Limitations

- An open book curves near the spine. A homography only flattens a **plane**, so text near the spine stays slightly bent.
- A white page on a white table with a **hard shadow** across it: the shadow edge has more contrast than the page edge, so the detector can follow the shadow (this is the 0/4 case in the synthetic hard set).

## What I learned

The textbook pipeline (Canny → largest 4-sided contour) found the page in only about half of my real photos, because printed text produces thousands of edges and the book spine breaks the page outline. Removing the text first with a morphological closing, then scoring many candidate quadrilaterals by the contrast across their sides, taught me that real images need a "propose many, verify each" design more than better thresholds.

## Built with

Python · OpenCV · NumPy · Tesseract: CSE381 Computer Vision, MSA University

## License

[MIT](LICENSE) © 2026 Karim Mohamed
