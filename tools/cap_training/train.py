import sys
from ultralytics import YOLO
ds, name, w, ep = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
m = YOLO(w)
m.train(data=f"{ds}/data.yaml", epochs=ep, imgsz=640, batch=32, project="runs", name=name, exist_ok=True,
        flipud=0.5, degrees=10, scale=0.3, hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, close_mosaic=5, max_det=1000,
        workers=8, verbose=False, plots=False, patience=100)
