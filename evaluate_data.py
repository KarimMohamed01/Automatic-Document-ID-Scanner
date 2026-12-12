"""Synthetic 'easy' test photos: a text page at a random perspective on a
blocky dark background with a lighting gradient and noise."""
import cv2
import numpy as np

from scanner import order_corners


def make_page(w=850, h=1100, seed=0):
    rng = np.random.default_rng(seed)
    page = np.full((h, w, 3), 245, np.uint8)
    cv2.putText(page, "CSE381 - Lecture Notes", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 3)
    y = 190
    while y < h - 80:
        x = 60
        while x < w - 120:
            ww = int(rng.integers(30, 110))
            cv2.rectangle(page, (x, y), (x + ww, y + 14), (40, 40, 40), -1)
            x += ww + 18
        y += 42
    return page


def make_photo(page, seed):
    rng = np.random.default_rng(seed)
    H, W = 1200, 1600
    bg = rng.integers(60, 140, (H // 40, W // 40, 3)).astype(np.uint8)
    bg = cv2.GaussianBlur(cv2.resize(bg, (W, H), interpolation=cv2.INTER_NEAREST), (31, 31), 0)
    ph, pw = page.shape[:2]
    base = np.array([[-pw, -ph], [pw, -ph], [pw, ph], [-pw, ph]], np.float32) * 0.42
    ang = np.deg2rad(rng.uniform(-20, 20))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    dst = ((base @ R.T) * 0.95 + [W / 2, H / 2] + rng.uniform(-90, 90, (4, 2))).astype(np.float32)
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, M, (W, H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    photo = np.where(mask[..., None] > 0, warped, bg)
    gx = np.linspace(rng.uniform(0.55, 0.8), 1.0, W)[None, :]
    gy = np.linspace(1.0, rng.uniform(0.7, 0.95), H)[:, None]
    photo = np.clip(photo * (gx * gy)[..., None] + rng.normal(0, 4, photo.shape), 0, 255)
    return photo.astype(np.uint8), order_corners(dst)
