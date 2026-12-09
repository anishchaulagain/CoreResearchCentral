"""Export the trained ColorMender heritage generator (cGAN + U-Net, PyTorch) to ONNX and verify it.
usage (from this folder):  python export_onnx.py
reads  ../kaggle_sync/G_heritage_ft.pt   writes  colormender_heritage.onnx"""
import os, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "..", "kaggle_sync", "G_heritage_ft.pt")
OUT = os.path.join(HERE, "colormender_heritage.onnx")

class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))
class ResUNet(nn.Module):
    """U-Net generator with a ResNet-34 encoder. Input: L/50-1 (N,1,H,W). Output: ab/110 (N,2,H,W) in [-1,1]."""
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet34(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.u4 = Up(512, 256, 256); self.u3 = Up(256, 128, 128); self.u2 = Up(128, 64, 64); self.u1 = Up(64, 64, 64)
        self.u0 = Up(64, 1, 32); self.head = nn.Sequential(nn.Conv2d(32, 2, 1), nn.Tanh())
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, L):
        x = (((L + 1) / 2).repeat(1, 3, 1, 1) - self.m) / self.s
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        y = self.u4(s4, s3); y = self.u3(y, s2); y = self.u2(y, s1); y = self.u1(y, s0); y = self.u0(y, L)
        return self.head(y)

G = ResUNet().eval()
G.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
dummy = torch.zeros(1, 1, 128, 128)
torch.onnx.export(G, dummy, OUT, input_names=["L_norm"], output_names=["ab_norm"], opset_version=17,
                  dynamic_axes={"L_norm": {0: "batch", 2: "height", 3: "width"}, "ab_norm": {0: "batch", 2: "height", 3: "width"}})
import onnxruntime as ort          # loading the file in onnxruntime also validates the graph
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
worst = 0.0
for shape in [(1, 1, 128, 128), (4, 1, 128, 128), (1, 1, 256, 256), (1, 1, 192, 320)]:
    x = torch.rand(*shape) * 2 - 1
    with torch.no_grad(): ref = G(x).numpy()
    got = sess.run(None, {"L_norm": x.numpy()})[0]
    d = float(np.abs(ref - got).max()); worst = max(worst, d)
    print(f"parity {shape}: max |torch - onnx| = {d:.2e}")
print(f"ONNX model OK: {OUT}  ({os.path.getsize(OUT) / 1e6:.1f} MB), worst difference {worst:.1e}")
