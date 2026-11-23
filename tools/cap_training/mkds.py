"""Build a YOLO training set of tube caps (top view) from one labelled photo.
usage: mkds.py <out_dir> <holdout:0|1>   holdout=1 -> train on upper box, validate on lower box
"""
import cv2, numpy as np, os, sys, glob, random
out, hold = sys.argv[1], int(sys.argv[2])
random.seed(0); np.random.seed(0)
src = cv2.imread("/home/qute/projects/Specimen_Yolo/sample.jpeg"); H, W = src.shape[:2]
k = W / 1500
gt = np.vstack([np.load("smp/hough.npy"), [1280, 562, 32]]) * k
gt[:, 2] = np.median(gt[:, 2]) * 1.04
SPLIT = 992 * k
negs = [cv2.imread(f"imgs/img{i}.jpg") for i in (1, 3, 5, 7, 9, 10, 12, 14, 16, 17)]
def neg_patch(n=640):
    im = random.choice(negs); s = random.uniform(0.3, 1.0) * min(im.shape[:2])
    x = random.uniform(0, im.shape[1] - s); y = random.uniform(0, im.shape[0] - s)
    return cv2.resize(im[int(y):int(y + s), int(x):int(x + s)], (n, n))
def tinted(img, caps):
    mode = random.random()
    if mode < 0.4 or not len(caps): return img
    img = img.copy(); same = np.array(random_color()) if mode < 0.7 else None
    for x, y, r in caps:
        col = same if same is not None else np.array(random_color())
        x0, y0, x1, y1 = int(x - r), int(y - r), int(x + r) + 1, int(y + r) + 1
        x0, y0 = max(x0, 0), max(y0, 0); roi = img[y0:y1, x0:x1]
        if roi.size == 0: continue
        m = np.zeros(roi.shape[:2], np.float32); cv2.circle(m, (int(x - x0), int(y - y0)), int(r * 0.97), 1, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(1, r * 0.04))[..., None]
        roi[:] = (roi * (1 - m) + roi * (col / 255.0) * m).astype(np.uint8)
    return img
def random_color():
    hsv = np.uint8([[[random.randint(0, 179), random.randint(60, 255), random.randint(110, 255)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
def sample(split):
    d = random.choice([18, 24, 30, 40, 50, 64, 80, 100, 130, 160]) * random.uniform(0.85, 1.15)  # cap diameter in the 640 crop
    s = 640 * (2 * gt[0, 2] / 1.04) / d            # source window side
    ylo, yhi = (0, H) if split == "all" else ((0, SPLIT) if split == "train" else (SPLIT, H))
    cx = random.uniform(-0.15 * s, W + 0.15 * s); cy = random.uniform(ylo - 0.1 * s, yhi + 0.1 * s)
    x0, y0 = cx - s / 2, cy - s / 2
    if split == "train": y0 = min(y0, SPLIT - s) if s < SPLIT else y0
    if split == "val": y0 = max(y0, SPLIT)
    if split == "train" and s >= SPLIT: return None
    M = np.float32([[640 / s, 0, -x0 * 640 / s], [0, 640 / s, -y0 * 640 / s]])
    caps = gt.copy(); caps[:, 0] = (caps[:, 0] - x0) * 640 / s; caps[:, 1] = (caps[:, 1] - y0) * 640 / s; caps[:, 2] *= 640 / s
    if split == "train":   # hide everything below the split line
        lim = (SPLIT - y0) * 640 / s
    else: lim = None
    win = cv2.warpAffine(tinted(src, gt) if False else src, M, (640, 640), flags=cv2.INTER_AREA if s > 640 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    inside = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (640, 640), flags=cv2.INTER_NEAREST)
    if split == "val": inside[: max(0, int((SPLIT - y0) * 640 / s))] = 0
    if lim is not None: inside[max(0, int(lim)):] = 0
    bg = neg_patch() if random.random() < 0.7 else np.full((640, 640, 3), random.randint(60, 200), np.uint8)
    keep = [(x, y, r) for x, y, r in caps if -r < x < 640 + r and -r < y < 640 + r]
    win = tinted(win, keep)
    win = np.where(inside[..., None] > 0, win, bg)
    a, b = random.uniform(0.75, 1.25), random.uniform(-25, 25)
    win = np.clip(win.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if random.random() < 0.25: win = cv2.GaussianBlur(win, (0, 0), random.uniform(0.5, 1.5))
    labels = []
    for x, y, r in keep:
        bx0, by0, bx1, by1 = max(x - r, 0), max(y - r, 0), min(x + r, 640), min(y + r, 640)
        if bx1 <= bx0 or by1 <= by0: continue
        vis = (bx1 - bx0) * (by1 - by0) / (4 * r * r)
        xi, yi = int(np.clip(x, 0, 639)), int(np.clip(y, 0, 639))
        if vis < 0.55 or inside[yi, xi] == 0: continue
        labels.append((0, (bx0 + bx1) / 1280, (by0 + by1) / 1280, (bx1 - bx0) / 640, (by1 - by0) / 640))
    kk = random.randint(0, 3); win = np.ascontiguousarray(np.rot90(win, kk))
    for _ in range(kk): labels = [(c, y, 1 - x, h, w) for c, x, y, w, h in labels]
    return win, labels
def write(split, name, n, mode):
    os.makedirs(f"{out}/images/{name}", exist_ok=True); os.makedirs(f"{out}/labels/{name}", exist_ok=True)
    i = 0
    while i < n:
        r = sample(mode)
        if r is None: continue
        im, lb = r
        cv2.imwrite(f"{out}/images/{name}/{i:04d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, random.randint(70, 95)])
        open(f"{out}/labels/{name}/{i:04d}.txt", "w").write("".join("%d %.6f %.6f %.6f %.6f\n" % l for l in lb)); i += 1
    for j in range(n // 8):   # pure negatives
        cv2.imwrite(f"{out}/images/{name}/neg{j:03d}.jpg", neg_patch()); open(f"{out}/labels/{name}/neg{j:03d}.txt", "w").close()
write(out, "train", 900, "train" if hold else "all")
write(out, "val", 120, "val" if hold else "all")
open(f"{out}/data.yaml", "w").write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n  0: cap\n")
# preview
fs = sorted(glob.glob(f"{out}/images/train/0*.jpg"))[:8]; tiles = []
for f in fs:
    im = cv2.imread(f)
    for l in open(f.replace("images", "labels").replace(".jpg", ".txt")):
        _, x, y, w, h = map(float, l.split()); cv2.rectangle(im, (int((x - w / 2) * 640), int((y - h / 2) * 640)), (int((x + w / 2) * 640), int((y + h / 2) * 640)), (0, 255, 0), 2)
    tiles.append(cv2.resize(im, (400, 400)))
cv2.imwrite(f"{out}/preview.jpg", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
