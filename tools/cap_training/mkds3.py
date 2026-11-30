"""Build a YOLO training set of tube caps (top view) from labelled photos.
usage: mkds3.py <out_dir>
Source 1: dense box of white caps (Hough ground truth). Source 2: blue screw caps in a rack whose
empty holes were being counted as caps -- they are background here, i.e. hard negatives.
Source 3: pink screw caps in a gridded cardboard box (hand-labelled); empty cells are background.
"""
import cv2, numpy as np, os, sys, glob, random
out = sys.argv[1]
random.seed(0); np.random.seed(0)
P = "/home/qute/projects/Specimen_Yolo/"
s1 = cv2.imread(P + "sample.jpeg"); k = s1.shape[1] / 1500
g = np.vstack([np.load("smp/hough.npy"), [1280, 562, 32]]) * k; r1 = np.median(g[:, 2]) * 1.04
gt1 = np.stack([g[:, 0], g[:, 1], np.full(len(g), 2 * r1), np.full(len(g), 2 * r1)], 1)
s2 = cv2.imread(P + "KakaoTalk_20261130_115426818.jpg"); k2 = s2.shape[0] / 2400
b2 = np.array([[345, 562, 260, 274], [356, 809, 258, 263], [335, 297, 260, 297], [358, 1068, 259, 255], [361, 1299, 255, 268],
               [814, 348, 256, 273], [383, 1776, 249, 269], [372, 1535, 252, 289], [386, 2005, 254, 288]], np.float32) * k2
gt2 = np.stack([b2[:, 0] + b2[:, 2] / 2, b2[:, 1] + b2[:, 3] / 2, b2[:, 2], b2[:, 3]], 1)
s3 = cv2.imread(P + "KakaoTalk_20261130_164723298_01.jpg"); b3 = np.load("n3/gt_pink.npy")
gt3 = np.stack([b3[:, 0] + b3[:, 2] / 2, b3[:, 1] + b3[:, 3] / 2, b3[:, 2], b3[:, 3]], 1)
SRC = [(s1, gt1, True), (s2, gt2, False), (s3, gt3, True)]
negs = [cv2.imread(f"imgs/img{i}.jpg") for i in (1, 3, 5, 7, 9, 10, 12, 14, 16, 17)]
def neg_patch(n=640):
    im = random.choice(negs); s = random.uniform(0.3, 1.0) * min(im.shape[:2])
    x = random.uniform(0, im.shape[1] - s); y = random.uniform(0, im.shape[0] - s)
    return cv2.resize(im[int(y):int(y + s), int(x):int(x + s)], (n, n))
def random_color():
    hsv = np.uint8([[[random.randint(0, 179), random.randint(60, 255), random.randint(110, 255)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
def tinted(img, caps):
    mode = random.random()
    if mode < 0.4 or not len(caps): return img
    img = img.copy(); same = np.array(random_color()) if mode < 0.7 else None
    for x, y, w, _ in caps:
        r = w / 2; col = same if same is not None else np.array(random_color())
        x0, y0, x1, y1 = max(int(x - r), 0), max(int(y - r), 0), int(x + r) + 1, int(y + r) + 1; roi = img[y0:y1, x0:x1]
        if roi.size == 0: continue
        m = np.zeros(roi.shape[:2], np.float32); cv2.circle(m, (int(x - x0), int(y - y0)), int(r * 0.97), 1, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(1, r * 0.04))[..., None]
        roi[:] = (roi * (1 - m) + roi * (col / 255.0) * m).astype(np.uint8)
    return img
def sample(si):
    src, gt, tint = SRC[si]; H, W = src.shape[:2]; D = float(np.median(gt[:, 2]))
    d = random.choice([18, 24, 30, 40, 50, 64, 80, 100, 130, 160] + ([200] if si == 1 else [])) * random.uniform(0.85, 1.15)
    s = 640 * D / d
    if si == 1:   # stay around the rack so the empty holes show up often
        cx = random.uniform(0, W * 0.6); cy = random.uniform(0, H)
    elif si == 2:   # stay around the box so the empty cells show up often
        cx = random.uniform(W * 0.15, W * 0.85); cy = random.uniform(H * 0.28, H * 0.82)
    else:
        cx = random.uniform(-0.15 * s, W + 0.15 * s); cy = random.uniform(-0.1 * s, H + 0.1 * s)
    x0, y0 = cx - s / 2, cy - s / 2; f = 640 / s
    M = np.float32([[f, 0, -x0 * f], [0, f, -y0 * f]])
    caps = gt.copy(); caps[:, 0] = (caps[:, 0] - x0) * f; caps[:, 1] = (caps[:, 1] - y0) * f; caps[:, 2:] *= f
    win = cv2.warpAffine(src, M, (640, 640), flags=cv2.INTER_AREA if s > 640 else cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (640, 640), flags=cv2.INTER_NEAREST)
    bg = neg_patch() if random.random() < 0.7 else np.full((640, 640, 3), random.randint(60, 200), np.uint8)
    keep = [c for c in caps if -c[2] / 2 < c[0] < 640 + c[2] / 2 and -c[3] / 2 < c[1] < 640 + c[3] / 2]
    if tint: win = tinted(win, keep)
    win = np.where(inside[..., None] > 0, win, bg)
    a, b = random.uniform(0.75, 1.25), random.uniform(-25, 25)
    win = np.clip(win.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if random.random() < 0.25: win = cv2.GaussianBlur(win, (0, 0), random.uniform(0.5, 1.5))
    labels = []
    for x, y, w, h in keep:
        bx0, by0, bx1, by1 = max(x - w / 2, 0), max(y - h / 2, 0), min(x + w / 2, 640), min(y + h / 2, 640)
        if bx1 <= bx0 or by1 <= by0: continue
        if (bx1 - bx0) * (by1 - by0) / (w * h) < 0.55 or inside[int(np.clip(y, 0, 639)), int(np.clip(x, 0, 639))] == 0: continue
        labels.append((0, (bx0 + bx1) / 1280, (by0 + by1) / 1280, (bx1 - bx0) / 640, (by1 - by0) / 640))
    kk = random.randint(0, 3); win = np.ascontiguousarray(np.rot90(win, kk))
    for _ in range(kk): labels = [(c, y, 1 - x, h, w) for c, x, y, w, h in labels]
    return win, labels
def write(name, n):
    os.makedirs(f"{out}/images/{name}", exist_ok=True); os.makedirs(f"{out}/labels/{name}", exist_ok=True)
    for i in range(n):
        im, lb = sample((0, 0, 2, 1)[i % 4])
        cv2.imwrite(f"{out}/images/{name}/{i:04d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, random.randint(70, 95)])
        open(f"{out}/labels/{name}/{i:04d}.txt", "w").write("".join("%d %.6f %.6f %.6f %.6f\n" % l for l in lb))
    for j in range(n // 8):   # pure negatives
        cv2.imwrite(f"{out}/images/{name}/neg{j:03d}.jpg", neg_patch()); open(f"{out}/labels/{name}/neg{j:03d}.txt", "w").close()
write("train", 1400); write("val", 160)
open(f"{out}/data.yaml", "w").write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n  0: cap\n")
fs = [f"{out}/images/train/{i:04d}.jpg" for i in (2, 6, 10, 14, 18, 22, 26, 30)]; tiles = []
for f in fs:
    im = cv2.imread(f)
    for l in open(f.replace("images", "labels").replace(".jpg", ".txt")):
        _, x, y, w, h = map(float, l.split()); cv2.rectangle(im, (int((x - w / 2) * 640), int((y - h / 2) * 640)), (int((x + w / 2) * 640), int((y + h / 2) * 640)), (0, 255, 0), 2)
    tiles.append(cv2.resize(im, (400, 400)))
cv2.imwrite(f"{out}/preview.jpg", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
