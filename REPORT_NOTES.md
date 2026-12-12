# Report notes: Project 1, Document & ID Scanner

These are notes to build your report and prepare for questions, written in the formats used in the CSE381 lectures. Write the report in your own words, and put in **your** numbers and pictures (from `results/` in Drive).

---

## 1. Suggested report structure (≈ 6–8 pages)

1. **Problem & users**: phone photo at an angle → flat scan. Students digitising notes, and the department digitising Arabic material.
2. **Data**: how many photos, which phone (iPhone, HEIC), the conditions you varied (angle, light, background, book vs single sheet). Show 4 example photos.
3. **Pipeline**: a diagram plus the stage table from the README. Show one debug image per stage, from `output/debug/`.
4. **Homography math**: homogeneous coordinates, the DLT system (2 equations per point → 8 equations → SVD), why 4 corners are enough.
5. **Baseline vs improved**: why the simple method failed on real photos, and what fixed it (text removal + candidate scoring).
6. **Results**: the table in §4 below with your numbers. Include 2–3 good scans.
7. **Failure analysis**: §3 below, with your own failure photos.
8. **Stretch goals**: automatic corners, searchable PDF, A4 / ID sizes, HEIC.
9. **Conclusion + future work**: page de-curving for books, a learned detector (Weeks 11–12).

---

## 2. Design answer (the course's 3-part template)

**(a) Stages:** 1. Grayscale + downscale with `INTER_AREA` → 2. morphological closing to remove text → 3. Gaussian 5×5 + Canny → 4. candidate quadrilaterals (contours, Otsu "paper" mask, Hough line pairs) → 5. pick the best by contrast across its 4 sides → 6. DLT homography from the 4 corners → 7. `warpPerspective` → 8. adaptive threshold + median 3.

**(b) Justify each stage in one sentence:**
- **Downscale with `INTER_AREA`:** it averages pixels (blur, then subsample), so detection is fast and doesn't alias (L3).
- **Closing:** text strokes are thinner than the kernel, so they disappear while the page outline stays (L2).
- **Canny:** gives thin, connected page edges that survive lighting changes (L4).
- **Several candidate sources:** if one breaks (for example a contour opened by the book spine), another still proposes the page.
- **Contrast score:** a real page edge has bright paper inside and darker background outside, which a text line or fold doesn't.
- **Homography:** a flat page seen from any viewpoint is related to the flat scan by exactly one H, and 4 points fix its 8 DoF (L6).
- **Adaptive threshold:** compares each pixel with its own neighbourhood, so a shadow across the page doesn't turn black (L2).
- **Median 3:** removes isolated salt-and-pepper specks left by thresholding (L2).

**(c) Failure + fix:** an open book curls near the spine, so the page isn't a plane and one homography can't flatten it. Fix: press the book flat or scan single sheets. Advanced fix: split the page into strips, give each strip its own homography, and stitch them.

---

## 3. Failure analysis (Symptom → Stage → Cause → Fix)

| Symptom | Stage | Cause | Fix |
|---|---|---|---|
| "none (full frame)": no page found (baseline, on most book photos) | contour detection | text makes thousands of edges, and the spine replaces the page's left edge, so the outline is never one closed 4-sided contour | remove text first (closing). Also propose candidates from regions and Hough lines, not only contours |
| Corner placed on the neighbouring page or the hand (baseline, IMG_0484) | Hough fallback | it takes the *outermost* lines, which belong to the other page or the desk | score every candidate by contrast across its sides, and let corners slide along the true edges |
| White page, white table, hard shadow: the quad follows the shadow | candidate scoring | the shadow is a real edge (L4: "shadow edges are real edges but not object boundaries") with more contrast than paper vs white table | use a darker or textured background. Diffuse light. Or check the corners in Step 7 |
| Text near the spine is bent in the scan | homography | the page surface is curved, but H assumes a plane | flatten the page. Shoot from straight above. Future work: piecewise homographies |
| Colab "stuck" for 10+ min | PDF / OCR | 12 MP pages encoded to PNG + OCR, ×40 pages, and no progress output | shrink pages to ≤ 2000 px, progress per page, 60 s timeout per page |

---

## 4. Results table: fill in from the notebook

| Test set | Baseline | Improved |
|---|---|---|
| Synthetic easy (20) | 20/20 (0.14 % error) | 20/20 (0.02 %) |
| Synthetic hard (28) | 15/28 | 23/28 |
| **Your photos (32)**, page found | 17 / 32 | 32 / 32 |
| **Your photos**, page *correct* (count by eye in Step 6) | __ / __ | __ / __ |
| Optional: mean corner error on 15 labelled photos (`evaluate.py --real`) | __ % | __ % |

---

## 5. Questions you may be asked (with short answers)

- **Why are 4 corners enough?** H is 3×3 but defined up to scale → 8 DoF. Each point pair gives 2 equations → 4 pairs (L6).
- **Why divide by w′?** That's the perspective division. Without it the coordinates are scaled wrong (L6 Example 1).
- **Is a homography valid here?** Yes: a document is a plane, and that's one of the two valid cases (L6). For a curled book page it's only approximately valid.
- **Why didn't you use RANSAC?** We have exactly 4 detected corners, not hundreds of noisy feature matches, so there are no outliers to vote out. RANSAC would matter if the page were matched with SIFT/ORB features (L5–L6).
- **Canny's two thresholds?** Strong pixels start edges, weak pixels continue them only if connected (hysteresis) (L4).
- **Why (ρ, θ) for Hough lines?** Bounded parameters, and vertical lines work, unlike y = mx + b (L4).
- **Closing vs opening?** Closing (dilate → erode) removes small *dark* things on bright areas, like text on paper. Opening removes small *bright* things (L2 family of operations).
- **Adaptive vs Otsu/global threshold?** One global T can't serve both a shadowed and a lit part of the page. The local threshold adapts (L2).
- **Why `INTER_AREA` when shrinking?** Subsampling without blurring first aliases. Area averaging is the blur (L3).
- **Why is the green weight largest in grayscale?** The eye is most sensitive to green: Y = 0.299R + 0.587G + 0.114B (L1).
