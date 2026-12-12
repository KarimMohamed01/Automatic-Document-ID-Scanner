"""Harder synthetic photos that mimic real-world failures:
white table, wood/cloth texture, page nearly filling the frame, strong shadow."""
import cv2, numpy as np
from scanner import order_corners

def text_page(rng, w=1275, h=1650):
    p = np.full((h, w, 3), 240, np.uint8)
    for y in range(120, h - 80, 46):
        x = 70
        while x < w - 150:
            ww = int(rng.integers(30, 140)); cv2.rectangle(p, (x, y), (x + ww, y + 16), (35, 35, 35), -1); x += ww + 20
    return p

def background(kind, rng, H, W):
    if kind == "white":      # light table, low contrast
        bg = np.full((H, W, 3), 205, np.float32) + rng.normal(0, 6, (H, W, 3))
    elif kind == "wood":     # strong grain lines
        x = np.linspace(0, 30, W)[None, :] + rng.normal(0, 1, (H, 1)).cumsum(0) * 0.05
        g = (np.sin(x) * 0.5 + 0.5)[..., None]
        bg = np.concatenate([g * 60 + 70, g * 50 + 100, g * 40 + 140], 2) + rng.normal(0, 8, (H, W, 3))
    elif kind == "cloth":    # busy pattern
        # woven/printed fabric: coloured blocks, softened like a real photo
        bg = cv2.resize(rng.integers(30, 200, (H // 60, W // 60, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        bg = cv2.GaussianBlur(bg, (0, 0), 6).astype(np.float32) + rng.normal(0, 10, (H, W, 3))
    else:
        bg = np.full((H, W, 3), 80, np.float32)
    return bg

def hard_photo(seed, kind, fill=0.7, shadow=0.5):
    rng = np.random.default_rng(seed)
    H, W = 1512, 2016   # half iPhone resolution (detection runs at 640 px anyway)
    if rng.random() < 0.5: H, W = W, H   # portrait / landscape
    page = text_page(rng)
    ph, pw = page.shape[:2]
    s = fill * min(W / pw, H / ph)
    cx, cy = W / 2 + rng.uniform(-0.05, 0.05) * W, H / 2 + rng.uniform(-0.05, 0.05) * H
    base = np.array([[-pw, -ph], [pw, -ph], [pw, ph], [-pw, ph]], np.float32) * s / 2
    a = np.deg2rad(rng.uniform(-15, 15)); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    dst = base @ R.T + [cx, cy] + rng.uniform(-0.04, 0.04, (4, 2)) * min(W, H)
    dst = dst.astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]]), dst)
    warped = cv2.warpPerspective(page, M, (W, H)).astype(np.float32)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    mask = cv2.GaussianBlur(mask, (5, 5), 0)[..., None] / 255.0
    img = warped * mask + background(kind, rng, H, W) * (1 - mask)
    # diagonal shadow (e.g. the phone/hand) + vignetting
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sh = 1 - shadow * (cv2.GaussianBlur(((xx / W + yy / H) < rng.uniform(0.6, 1.0)).astype(np.float32), (0, 0), 30))
    img = np.clip(img * sh[..., None] + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    return img, order_corners(dst)

CASES = [("dark", 0.7, 0.3), ("white", 0.7, 0.3), ("wood", 0.7, 0.4), ("cloth", 0.65, 0.3),
         ("dark", 0.92, 0.3), ("wood", 0.9, 0.5), ("white", 0.88, 0.5)]
