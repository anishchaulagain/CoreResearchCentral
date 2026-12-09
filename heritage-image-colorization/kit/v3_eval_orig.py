"""Original Keras generator: predictions on heritage test photos, landscape test images and the 10 Nepalese photos (GPU 1)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import glob, json, numpy as np, cv2, tensorflow as tf
for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
SIZE = 128; OUT = "/kaggle/working/v3eval"; os.makedirs(OUT, exist_ok=True)
HN = "/kaggle/working/heritagenet"
sp = json.load(open("/kaggle/working/v3/split.json"))
def center_square(img):
    h, w = img.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]
def her_gray(f):
    bgr = cv2.resize(center_square(cv2.imread(os.path.join(HN, f))), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
def _find_color_dir():
    d = [x for x in glob.glob("/kaggle/input/**/color", recursive=True) if os.path.isdir(x) and len(os.listdir(x)) > 5000]
    if d: return d[0]
    import kagglehub
    root = kagglehub.dataset_download("theblackmamba31/landscape-image-colorization")
    return [x for x in glob.glob(f"{root}/**/color", recursive=True) if os.path.isdir(x)][0]
color_dir = _find_color_dir()
def land_gray(f):
    return cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(color_dir, f)), cv2.COLOR_BGR2GRAY), (SIZE, SIZE)).astype(np.float32) / 255
def nep_gray(p):
    bgr = cv2.resize(center_square(cv2.imread(p)), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
G = tf.keras.models.load_model("/kaggle/working/cm/generator_model.h5", compile=False)
pred = lambda X: np.clip(G.predict(np.stack(X)[..., None], batch_size=32, verbose=0), 0, 1).astype(np.float32)
np.save(f"{OUT}/orig_heritage_test.npy", pred([her_gray(f) for f in sp["heritage_test"]]))
np.save(f"{OUT}/orig_landscape_test.npy", pred([land_gray(f) for f in sp["landscape_test"]]))
np.save(f"{OUT}/orig_nepal.npy", pred([nep_gray(p) for p in sorted(glob.glob("/kaggle/working/cm/nepal/*.jpg"))]))
print("original-model predictions saved")
