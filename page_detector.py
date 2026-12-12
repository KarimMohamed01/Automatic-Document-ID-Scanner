"""
Robust page detection for real phone photos (books on desks, wood grain,
shadows, curled neighbouring pages, hands in the frame).

Idea, in 3 steps:
  1. REMOVE THE TEXT. A morphological closing (dilate then erode) with a
     kernel larger than a text stroke erases dark text from white paper but
     keeps the large page shape. Edges computed afterwards come from the page
     outline, not from thousands of letters.
  2. GENERATE CANDIDATE QUADRILATERALS from three independent sources:
       a) contours of Canny edges on the text-free image
       b) brightness/"paper-ness" segmentation at several thresholds
       c) pairs of Hough lines (two roughly parallel + two roughly parallel)
  3. SCORE every candidate by the CONTRAST ACROSS ITS 4 SIDES: paper inside
     should be brighter (and less coloured) than what lies just outside.
     The best one is then refined corner by corner (hill climbing).

All of this runs on a ~640 px copy, so it is fast even for 12 MP iPhone photos.
"""
import cv2
import numpy as np

WORK_SIZE = 640


def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


def order_corners(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                 # clockwise in image coords
    start = np.argmin(pts.sum(1))              # top-left first
    return np.roll(pts, -start, axis=0).astype(np.float32)


# ----------------------------------------------------------------------------
# Step 1: preprocessing
# ----------------------------------------------------------------------------
def preprocess(image):
    h, w = image.shape[:2]
    s = WORK_SIZE / max(h, w)
    small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(max(small.shape) / 55),) * 2)
    no_text = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k, iterations=2)
    no_text = cv2.medianBlur(no_text, 5)
    hsv = cv2.cvtColor(no_text, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(no_text, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # "paper-ness": bright AND not coloured (wood/skin/cloth are saturated)
    paper = gray - 0.6 * hsv[..., 1]
    paper = cv2.GaussianBlur(paper, (5, 5), 0)
    return s, small, no_text, gray, paper


# ----------------------------------------------------------------------------
# Step 3: scoring
# ----------------------------------------------------------------------------
def _sample(img, pts):
    h, w = img.shape
    x = np.round(pts[..., 0]).astype(int)
    y = np.round(pts[..., 1]).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    v = np.zeros(x.shape, np.float32)
    v[inside] = img[y[inside], x[inside]]
    return v, inside


def side_scores(quad, paper, n=40, offs=(3, 7)):
    """Contrast (inside minus outside) along each of the 4 sides."""
    scores = []
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = q - p
        L = np.linalg.norm(d) + 1e-6
        nrm = np.array([d[1], -d[0]]) / L            # outward normal (clockwise quad)
        t = np.linspace(0.1, 0.9, n)[:, None]
        base = p + t * d
        vals, valid = [], []
        for o in offs:
            vin, ok1 = _sample(paper, base - nrm * o)
            vout, ok2 = _sample(paper, base + nrm * o)
            vals.append(vin - vout)
            valid.append(ok1 & ok2)
        vals, valid = np.stack(vals), np.stack(valid)
        frac_valid = valid.mean()
        if frac_valid < 0.5:            # side runs along the photo border
            scores.append(15.0)
            continue
        c = np.clip(vals[valid], -30, 50)
        scores.append(float(np.mean(c)))
    return np.array(scores)


def quad_score(quad, paper, img_area):
    ss = side_scores(quad, paper)
    area = cv2.contourArea(quad.astype(np.float32)) / img_area
    # every side must be supported -> blend mean with the weakest side
    return 0.5 * ss.mean() + 0.5 * ss.min() + 12 * area, ss


def valid_quad(quad, shape, min_area=0.08):
    h, w = shape
    q = quad.astype(np.float32)
    if not cv2.isContourConvex(q):
        return False
    a = cv2.contourArea(q) / (h * w)
    if a < min_area or a > 0.995:
        return False
    m = 0.03 * max(h, w)
    if (q[:, 0] < -m).any() or (q[:, 0] > w + m).any() or (q[:, 1] < -m).any() or (q[:, 1] > h + m).any():
        return False
    for i in range(4):                                   # interior angles 35..145 deg
        a1, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a1 - b, c - b
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        if not (-0.82 < cos < 0.82):
            return False
    sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    if min(sides) < 0.12 * max(h, w):
        return False
    return True


# ----------------------------------------------------------------------------
# Step 2: candidate generation
# ----------------------------------------------------------------------------
def quad_from_contour(c):
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_corners(ap)
        if len(ap) < 4:
            break
    return None


def candidates_from_edges(gray_no_text):
    out, maps = [], []
    g = cv2.GaussianBlur(gray_no_text.astype(np.uint8), (5, 5), 0)
    med = np.median(g)
    for lo, hi in [(0.66 * med, 1.33 * med), (20, 60), (40, 120)]:
        e = cv2.Canny(g, int(lo), int(hi))
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        maps.append(e)
        cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cs, key=cv2.contourArea, reverse=True)[:12]:
            q = quad_from_contour(c)
            if q is not None:
                out.append(q)
    return out, maps


def candidates_from_regions(paper):
    out = []
    p = cv2.normalize(paper, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    otsu, _ = cv2.threshold(p, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ths = sorted({int(otsu)} | {int(np.percentile(p, q)) for q in (35, 45, 55, 65, 75, 85)})
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(max(p.shape) / 60),) * 2)
    for t in ths:
        m = (p > t).astype(np.uint8) * 255
        for it in (1, 3):                                   # opening cuts thin bridges
            mm = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=it)
            cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(cs, key=cv2.contourArea, reverse=True)[:3]:
                q = quad_from_contour(c)
                if q is not None:
                    out.append(q)
    return out


def _line_intersection(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-3:
        return None
    return np.linalg.solve(A, [r1, r2])


def candidates_from_lines(edge_maps, max_per_group=7):
    lines = []
    for e in edge_maps:
        L = cv2.HoughLines(e, 1, np.pi / 180, threshold=int(0.12 * max(e.shape)))
        if L is not None:
            lines += [tuple(l[0]) for l in L[:40]]
    # non-maximum suppression of near-duplicate lines
    kept = []
    for r, t in lines:
        if all(abs(r - r2) > 12 or min(abs(t - t2), np.pi - abs(t - t2)) > np.deg2rad(6) for r2, t2 in kept):
            kept.append((r, t))
    if len(kept) < 4:
        return []
    # split into two orientation groups around the dominant angle
    ang = np.array([t for _, t in kept])
    dom = ang[0]
    diff = np.abs(((ang - dom) + np.pi / 2) % np.pi - np.pi / 2)
    g1 = [kept[i] for i in range(len(kept)) if diff[i] < np.deg2rad(30)][:max_per_group]
    g2 = [kept[i] for i in range(len(kept)) if diff[i] > np.deg2rad(55)][:max_per_group]
    out = []
    for i in range(len(g1)):
        for j in range(i + 1, len(g1)):
            for k in range(len(g2)):
                for l in range(k + 1, len(g2)):
                    pts = [_line_intersection(a, b) for a, b in
                           [(g1[i], g2[k]), (g1[i], g2[l]), (g1[j], g2[l]), (g1[j], g2[k])]]
                    if any(p is None for p in pts):
                        continue
                    out.append(order_corners(np.array(pts)))
    return out


# ----------------------------------------------------------------------------
# Refinement
# ----------------------------------------------------------------------------
def refine(quad, paper, img_area, shape):
    """Hill-climb each corner. Besides small x/y moves, a corner can SLIDE
    along either of its two sides: that keeps the neighbouring side on the
    same straight edge, so a corner that stopped short (e.g. at a book's
    spine) can travel along the page edge to the true corner."""
    best = quad.copy()
    best_s = quad_score(best, paper, img_area)[0]
    for step in (32, 16, 8, 4, 2, 1):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (-.7, -.7), (.7, -.7), (-.7, .7)]
                for j in (i - 1, (i + 1) % 4):            # slide along adjacent sides
                    d = best[i] - best[j]
                    d = d / (np.linalg.norm(d) + 1e-6)
                    dirs += [tuple(d), tuple(-d)]
                for dx, dy in dirs:
                    q = best.copy()
                    q[i] += (dx * step, dy * step)
                    if not valid_quad(q, shape, min_area=0.05):
                        continue
                    s = quad_score(q, paper, img_area)[0]
                    if s > best_s + 1e-3:
                        best, best_s, improved = q, s, True
    return best, best_s


# ----------------------------------------------------------------------------
# Sub-pixel edge fitting at higher resolution
# ----------------------------------------------------------------------------
def _intersect_lines(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, [x2 - x1, y2 - y1])
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def fit_edges(image, quad, max_side=1600, search=0.012):
    """For each side: walk along it, look a few pixels across it for the
    strongest bright-to-dark step (page -> background), fit a straight line
    to those points (robust Huber fit), then intersect neighbouring lines.
    Returns the refined quad in ORIGINAL image coordinates, or None."""
    h, w = image.shape[:2]
    f = min(1.0, max_side / max(h, w))
    g = cv2.cvtColor(cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    q = quad * f
    r = max(4, int(search * max(g.shape)))
    lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        L = np.linalg.norm(d)
        u = d / L
        nrm = np.array([u[1], -u[0]])                 # outward
        ts = np.linspace(0.08, 0.92, 80)
        offs = np.arange(-r, r + 1, 0.5)
        base = p0[None] + ts[:, None] * d[None]
        pts = base[:, None, :] + offs[None, :, None] * nrm[None, None, :]
        vals = cv2.remap(g, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        step = vals[:, :-4] - vals[:, 4:]              # inside minus outside (2 px apart)
        k = np.argmax(step, axis=1)
        strength = step[np.arange(len(ts)), k]
        good = strength > max(8, np.percentile(strength, 30))
        if good.sum() < 12:
            lines.append(None)
            continue
        best_off = offs[k + 2][good]
        edge_pts = (base[good] + best_off[:, None] * nrm[None]).astype(np.float32)
        lines.append(cv2.fitLine(edge_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    out = q.copy()
    for i in range(4):                                  # corner i = side(i-1) x side(i)
        la, lb = lines[i - 1], lines[i]
        if la is None or lb is None:
            continue
        p = _intersect_lines(la, lb)
        if p is not None and np.linalg.norm(p - q[i]) < 2.5 * r:
            out[i] = p
    return out / f


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def find_page(image, min_score=10.0, return_debug=False):
    """Return (corners in ORIGINAL image coords or None, info dict)."""
    s, small, no_text, gray, paper = preprocess(image)
    shape = gray.shape
    area = shape[0] * shape[1]

    c_edges, edge_maps = candidates_from_edges(gray)
    c_regions = candidates_from_regions(paper)
    c_lines = candidates_from_lines(edge_maps)
    sources = [("contour", c_edges), ("region", c_regions), ("lines", c_lines)]

    scored = []
    for name, cands in sources:
        for q in cands:
            if valid_quad(q, shape):
                sc, ss = quad_score(q, paper, area)
                scored.append((sc, name, q))
    info = {"n_candidates": len(scored), "scale": s, "no_text": no_text,
            "edges": np.max(np.stack(edge_maps), 0) if edge_maps else None}
    if not scored:
        return None, {**info, "method": "none", "score": 0.0}

    scored.sort(key=lambda x: -x[0])
    best = None
    for sc, name, q in scored[:3]:                     # refine the top 3
        rq, rs = refine(q, paper, area, shape)
        if best is None or rs > best[0]:
            best = (rs, name, rq)
    sc, name, q = best
    info.update(method=name, score=sc, sides=side_scores(q, paper))
    if sc < min_score:
        return None, {**info, "method": "none (low confidence)"}
    coarse = q / s
    fine = fit_edges(image, coarse)
    # keep the fine fit only if it still scores about as well (guards against
    # locking onto a strong text line or table edge near the page border)
    fine_small = order_corners(fine * s)
    if valid_quad(fine_small, shape, min_area=0.05) and \
            quad_score(fine_small, paper, area)[0] >= 0.9 * sc:
        return order_corners(fine), info
    return order_corners(coarse), info
