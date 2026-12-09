# TINGE: Transfer-Learned Cross-Site Image Colorization of Nepali Heritage Monuments

A conditional GAN with a U-Net encoder–decoder (ResNet-34 encoder) for automatic colorization. It is pre-trained on
general landscapes and fine-tuned on photos of Nepali heritage monuments. Testing uses six monument sites that are
never seen in training (270 photos) and 996 held-out landscape images. Baselines:
- Zhang et al. (ECCV 2016);
- the earlier cGAN from the authors' 2025 project;
- the uncolored grayscale input.

## Layout

| Path | Contents |
|---|---|
| `kit/v3_train.py` | Training. Six resumable phases, with a checkpoint after every epoch. A1/A2: landscape L1 then cGAN (15 + 75 epochs). B1/B2: heritage fine-tuning (10 + 15). C1/C2: heritage-only ablation without landscape pre-training (10 + 15). Seed 42, 128×128, batch 32, λ<sub>L1</sub> = 100. |
| `kit/v3_eval.py` | Final evaluation of all methods: PSNR, SSIM, LPIPS, CIEDE2000, MAE, colorfulness, FID; per image and per site |
| `kit/v3_eval_orig.py` | Predictions of the earlier Keras cGAN on the same test images |
| `kit/eval_file_list.json` | The 996 held-out landscape test images (file names) |
| `kaggle_notebooks/heritage_v3_resume.ipynb` | One-click Kaggle run: training (resumes from a checkpoint if present), then evaluation |
| `kaggle_notebooks/colormender_evaluation.ipynb` | Evaluation of the earlier cGAN on landscapes (results in `results/eval_original_model/`) |
| `tools/` | Helpers for a live Kaggle session: `kjup.py` client, `sync_v3.py` mirror, `recover_live.py`, `make_resume_notebook.py` |
| `onnx_model/` | ONNX export (`export_onnx.py`) and a command-line colorizer (`colorize.py`) |
| `analysis/make_figures.py` | Paper figures from the measured outputs |
| `results/eval_results/` | Measured test results: summary, per-site and per-image metrics for heritage and landscape test sets, evaluation logs |
| `results/kaggle_sync/` | `history.json` (per-epoch losses for every phase), `split.json` (exact train/val/test file lists and held-out sites), `train.log` |
| `results/eval_original_model/` | Landscape evaluation of the earlier cGAN |
| `results/real_training_log.csv` | Training log of the earlier cGAN (2025 project) |

## Data

Both datasets download automatically inside the training and evaluation scripts. Kaggle Internet must be on.
- **HeritageNet**: Hugging Face `delta275/HeritageNet`, photos of Nepali heritage sites. The six test sites are drawn
  at random with seed 42; `results/kaggle_sync/split.json` lists them.
- **Landscape colorization**: Kaggle `theblackmamba31/landscape-image-colorization`.

## Reproducing (Kaggle, GPU T4 ×2, Internet on)

1. Create a private Kaggle dataset containing:
   - `kit/v3_train.py`, `kit/v3_eval.py`, `kit/v3_eval_orig.py` and `kit/eval_file_list.json`;
   - the Zhang et al. release-v2 files (`colorization_deploy_v2.prototxt`, `colorization_release_v2.caffemodel`,
     `pts_in_hull.npy`) from the authors' public `richzhang/colorization` repository;
   - the earlier cGAN's `generator_model.h5`;
   - a `nepal/` folder of grayscale test photos.
2. Import `kaggle_notebooks/heritage_v3_resume.ipynb`, attach the dataset and click **Save & Run All**.
   - Training takes about 2 GPU-hours in total (all six phases, from `results/kaggle_sync/history.json`).
   - Outputs are written to `/kaggle/working/v3` (weights) and `/kaggle/working/v3eval` (results), then zipped.
3. Figures: copy `heritage_preds.npz` from the evaluation output into `results/eval_results/`, put the ONNX model in
   `onnx_model/`, then run `python analysis/make_figures.py`.

The trained weights, the earlier cGAN weights and the `nepal/` photos are **not in this repository**. Weights
exceed GitHub's file-size limit, and the photos are not ours to redistribute. Without `generator_model.h5` and
`nepal/`, the notebook stops at its input check. Remove those two entries from its `copy` list, and skip
`v3_eval_orig.py`, to train and evaluate TINGE alone.

## Using the model

```bash
pip install onnxruntime opencv-python numpy
python onnx_model/colorize.py -i old_photo.jpg -o colorized.png --model colormender_heritage.onnx
```

`ColorMender` in file names is the project's internal name for the model.
