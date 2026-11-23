"""Export YOLOE-11s (detection branch + visual-prompt encoder) to ONNX for the browser.

inputs : images (1,3,640,640) RGB 0-1 letterboxed
         vp_mask (1,1,80,80)  1 inside exemplar boxes (image coords / 8), else 0
         emb_in (1,1,512)     saved prompt embedding, used when use_vp == 0
         use_vp (1,)          1 -> embedding computed from vp_mask, 0 -> emb_in
outputs: output0 (1,5,8400)   cx,cy,w,h,score in 640 letterbox pixels (no NMS)
         emb (1,1,512)        embedding actually used (save it to reuse on other photos)
"""
import numpy as np, onnx, onnxruntime as ort, onnxslim, torch
from ultralytics import YOLOE
from ultralytics.nn.modules.head import YOLOEDetect

net = YOLOE("yoloe-11s-seg.pt").model.float().eval()
for p in net.parameters():
    p.requires_grad_(False)
head = net.model[-1]
head.__class__ = YOLOEDetect  # drop the mask branch, keep boxes + scores
head.export, head.format, head.dynamic = True, "onnx", False


class Wrap(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, images, vp_mask, emb_in, use_vp):
        y, x = [], images
        for m in self.n.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if isinstance(m, YOLOEDetect):
                vpe = m.get_vpe(x, vp_mask)
                emb = torch.where(use_vp.reshape(1, 1, 1) > 0.5, vpe, emb_in)
                out = m(x + [emb])
                return out, emb
            x = m(x)
            y.append(x if m.i in self.n.save else None)


w = Wrap(net).eval()
img = torch.rand(1, 3, 640, 640)
mask = torch.zeros(1, 1, 80, 80); mask[..., 30:40, 30:40] = 1
e0 = torch.nn.functional.normalize(torch.randn(1, 1, 512), dim=-1)
one, zero = torch.ones(1), torch.zeros(1)
with torch.no_grad():
    o1, e1 = w(img, mask, e0, one)
    o2, e2 = w(img, mask, e0, zero)
print("out", o1.shape, e1.shape)
torch.onnx.export(w, (img, mask, e0, one), "yoloe-11s-vp.onnx", opset_version=17, dynamo=False,
                  input_names=["images", "vp_mask", "emb_in", "use_vp"], output_names=["output0", "emb"])
onnx.save(onnxslim.slim("yoloe-11s-vp.onnx"), "yoloe-11s-vp.onnx")
s = ort.InferenceSession("yoloe-11s-vp.onnx")
f = lambda u: s.run(None, {"images": img.numpy(), "vp_mask": mask.numpy(), "emb_in": e0.numpy(), "use_vp": u.numpy()})
a, b = f(one), f(zero)
print("diff vp", np.abs(a[0] - o1.numpy()).max(), np.abs(a[1] - e1.numpy()).max())
print("diff emb", np.abs(b[0] - o2.numpy()).max(), np.abs(b[1] - e0.numpy()).max())
