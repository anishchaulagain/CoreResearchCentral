"""Colorize a grayscale (or color) photo with the ColorMender heritage model (ONNX).
usage:  python colorize.py -i input.jpg -o output.png [--model colormender_heritage.onnx] [--size 128]
Same command-line interface as the web app's backend/colorize.py, so it can replace that file directly.
Requires: pip install onnxruntime opencv-python numpy"""
import argparse, os, numpy as np, cv2, onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="input image (grayscale or color; color is converted to gray)")
ap.add_argument("-o", "--output", required=True, help="where to save the colorized image")
ap.add_argument("--model", default=os.path.join(HERE, "colormender_heritage.onnx"))
ap.add_argument("--size", type=int, default=128, help="network resolution (trained at 128; multiples of 32)")
a = ap.parse_args()

bgr = cv2.imread(a.image)
if bgr is None: raise SystemExit(f"cannot read {a.image}")
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
to_L = lambda g: cv2.cvtColor(np.repeat(g[..., None], 3, 2), cv2.COLOR_RGB2LAB)[..., :1]   # L in 0..100

# 1) predict the color channels at network resolution
small = cv2.resize(gray, (a.size, a.size), interpolation=cv2.INTER_AREA)
x = (to_L(small) / 50 - 1).transpose(2, 0, 1)[None].astype(np.float32)                   # (1,1,S,S)
sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
ab = sess.run(None, {"L_norm": x})[0][0].transpose(1, 2, 0) * 110                       # (S,S,2)

# 2) upsample colors to the original size and keep the original full-resolution brightness
h, w = gray.shape
ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_LINEAR)
lab = np.concatenate([to_L(gray), ab], 2).astype(np.float32)
rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
cv2.imwrite(a.output, cv2.cvtColor((rgb * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
print(f"Colorized image saved to {a.output}")
