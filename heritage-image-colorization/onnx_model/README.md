# ColorMender heritage model (ONNX)

`colormender_heritage.onnx` (98 MB, not stored in git because of its size) is the trained cGAN + U-Net generator. It has a ResNet-34 encoder, was trained on landscapes, and was then fine-tuned on Nepali heritage monuments (HeritageNet).
It matches the PyTorch model to within 8.5e-7 (checked at 128×128, 256×256, 192×320 and batch size 4).

## Inputs and outputs
| Name | Shape | Meaning |
|---|---|---|
| input `L_norm` | `[batch, 1, H, W]` float32 | Lightness from CIE Lab of the grayscale image, scaled as `L / 50 − 1` (range −1 to 1) |
| output `ab_norm` | `[batch, 2, H, W]` float32 | Predicted Lab color channels scaled as `ab / 110` (range −1 to 1) |

The model was trained at 128×128. Other sizes work if H and W are multiples of 32, but quality is best at 128.
Color image = Lab(L, ab × 110) converted to RGB. `colorize.py` handles all of this. It predicts colors at 128×128,
upsamples them, and keeps the original full-resolution brightness, so the output has the same size as the input.

## Use

**Python** (`pip install onnxruntime opencv-python numpy`):

    python colorize.py -i old_photo.jpg -o colorized.png

**In the web app:** `colorize.py` uses the same `-i / -o` arguments as `backend/colorize.py`. Copy `colorize.py` and
`colormender_heritage.onnx` into `backend/` and the Express server will use this model, not the Zhang et al. model.

**Node.js / browser:** load the file with `onnxruntime-node` or `onnxruntime-web`, feed `L_norm`, and do the Lab
conversion yourself (see `colorize.py`, which is about 15 lines).

## What to expect (measured on 6 held-out heritage sites, 270 photos)
LPIPS 0.153 (Zhang et al.: 0.173), CIEDE2000 9.77 (Zhang: 11.57), colorfulness 31.1 (real photos: 38.3).
Known weaknesses: sometimes tints skies orange or red, misses saturated reds (cloth, paint), and adds colored patches on roads and water.
On general landscapes, the landscape-only model (phase A2, `G_landscape.pt`) is better. This model is specialized for monuments.

Files: `export_onnx.py` re-exports the model from the trained PyTorch weights (`kaggle_sync/G_heritage_ft.pt` from training). It needs `pip install onnx`, ideally in a separate environment.
