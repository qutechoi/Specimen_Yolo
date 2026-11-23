"""Export the cap detector to dynamic ONNX and simulate the browser's two-pass policy."""
import sys, cv2, numpy as np, onnxruntime as ort, shutil, os
from ultralytics import YOLO
w = sys.argv[1]
f = YOLO(w).export(format="onnx", dynamic=True, simplify=True, opset=17, imgsz=1024, nms=False, device="cpu")
shutil.copy(f, "cap-yolo11s.onnx"); print("onnx bytes", os.path.getsize("cap-yolo11s.onnx"))
s = ort.InferenceSession("cap-yolo11s.onnx"); print([(i.name, i.shape) for i in s.get_inputs()], [(o.name, o.shape) for o in s.get_outputs()])
def nms(b, iou=0.5, cov=0.8):
    b = b[np.argsort(-b[:, 4])]; keep = []
    for q in b:
        ok = True
        for k in keep:
            ix = max(0, min(q[0]+q[2], k[0]+k[2]) - max(q[0], k[0])); iy = max(0, min(q[1]+q[3], k[1]+k[3]) - max(q[1], k[1])); it = ix*iy
            if it/(q[2]*q[3]+k[2]*k[3]-it) > iou or it/min(q[2]*q[3], k[2]*k[3]) > cov: ok = False; break
        if ok: keep.append(q)
    return np.array(keep).reshape(-1, 5)
def cap_pass(img, target):
    h, wd = img.shape[:2]; r = target/max(h, wd); nw, nh = max(1, round(wd*r)), max(1, round(h*r))
    W, H = int(np.ceil(nw/32)*32), int(np.ceil(nh/32)*32)
    c = np.full((H, W, 3), 114, np.uint8); c[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    o = s.run(None, {"images": c[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)/255})[0][0]
    k = o[4] >= 0.05; b = np.stack([(o[0, k]-o[2, k]/2)/r, (o[1, k]-o[3, k]/2)/r, o[2, k]/r, o[3, k]/r, o[4, k]], 1); b = nms(b)
    st = b[b[:, 4] >= 0.25]; d = float(np.median(np.minimum(st[:, 2], st[:, 3]))*r) if len(st) else 0
    return b, len(st), d
def detect_cap(img, log):
    target = 1024; b, n, d = cap_pass(img, target); log.append((target, n, round(d)))
    if n < 3:
        b2, n2, d2 = cap_pass(img, 1536); log.append((1536, n2, round(d2)))
        if n2 > n: b, n, d, target = b2, n2, d2, 1536
    if n >= 3:
        t = target
        if d < 30: t = min(1920, target*48/d)
        elif d > 130: t = max(416, target*64/d)
        t = round(t/32)*32
        if abs(t-target)/target > 0.2:
            b2, n2, d2 = cap_pass(img, t); log.append((t, n2, round(d2)))
            if n2 >= 3: b = b2
    st = b[b[:, 4] >= 0.25]; ref = np.median((st if len(st) >= 3 else b)[:, 2]*(st if len(st) >= 3 else b)[:, 3]) if len(b) else 0
    if ref > 0: a = b[:, 2]*b[:, 3]/ref; b = b[(a > 0.2) & (a < 5)]
    return b
def case(name, img, expect=None, save=False):
    log = []; b = detect_cap(img, log)
    print(name, img.shape[:2], "expect", expect, {c: int((b[:, 4] >= c).sum()) for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)}, "passes", log, flush=True)
    if save:
        o = img.copy()
        for x, y, w_, h, c in b:
            if c >= 0.3: cv2.circle(o, (int(x+w_/2), int(y+h/2)), max(3, int(min(w_, h)*0.2)), (0, 200, 0), -1)
        fz = 1300/max(o.shape[:2]); cv2.imwrite(f"smp/sim_{name}.jpg", cv2.resize(o, None, fx=fz, fy=fz))
    return b
src = cv2.imread("/home/qute/projects/Specimen_Yolo/sample.jpeg"); k = src.shape[1]/1500
gt = np.vstack([np.load("smp/hough.npy"), [1280, 562, 32]])*k
work = cv2.resize(src, (2400*src.shape[1]//src.shape[0], 2400), interpolation=cv2.INTER_AREA)   # app: MAX_WORK 2400
case("whole_app", work, 453, save=True)
case("whole_small", cv2.resize(src, (900, 1200), interpolation=cv2.INTER_AREA), 453)          # low-res photo
far = np.full((work.shape[0]*2, work.shape[1]*2, 3), 120, np.uint8); far[600:600+work.shape[0], 500:500+work.shape[1]] = work
case("far_shot", cv2.resize(far, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 453)     # box fills 1/4 of the frame
x0, y0, x1, y1 = [int(v*k) for v in (300, 1100, 700, 1400)]
n = int(((gt[:, 0]-gt[:, 2] > x0) & (gt[:, 0]+gt[:, 2] < x1) & (gt[:, 1]-gt[:, 2] > y0) & (gt[:, 1]+gt[:, 2] < y1)).sum())
case("zoom_in", src[y0:y1, x0:x1], f"{n} whole + cut ones", save=True)
rot = cv2.warpAffine(work, cv2.getRotationMatrix2D((work.shape[1]/2, work.shape[0]/2), 17, 0.8), (work.shape[1], work.shape[0]), borderValue=(90, 90, 90))
case("rotated17", rot, 453)
dark = np.clip(work.astype(np.float32)*0.55, 0, 255).astype(np.uint8); case("dark", dark, 453)
case("neg_room", cv2.imread("imgs/img10.jpg"), 0); case("neg_glass", cv2.imread("imgs/img3.jpg"), 0)
case("purple_caps_ood", cv2.imread("imgs/crop4.jpg"), "~58 (different cap type)")
