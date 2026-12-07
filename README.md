# RDHEI-Wavefront-ReLU96

Code and checkpoints for reversible data hiding in encrypted images (RDHEI) with a causally masked **ReLU-96** PixelCNN predictor, streaming wavefront inference, block-wise prediction-error expansion, and NZ-MSB Huffman coding.

## Official protocol

| Item | Choice |
|------|--------|
| Predictor | 11-layer masked PixelCNN, ReLU residual, 96 channels (~3.67M) |
| Training | COCO grayscale, 25001 images, 128×128, Smooth L1 + STE |
| Main checkpoint | `ckpt/relu96_full_c128.pth` |
| Inference | Streaming wavefront `g=4r+c` with layer cache; main capacity uses full-image `S=512` |
| Embedding | `d=16`, `T=33`, sign folding + block `e'=2e+b` + NZ-MSB Huffman |

## Layout

```
code/     model, streaming inference, embedding-rate / ablation scripts
hide/     two-stage embedding and Huffman pipeline
ckpt/     ReLU-96 / ReLU-64 / Gated-64 / dual-SL1 weights
speed/    CUDA-graph / fused-stream timing scripts
results/  ablation, three-dataset, and timing CSVs
```

## Requirements

- Python 3.8+
- PyTorch (CUDA recommended for timing experiments)
- OpenCV, NumPy, bitarray, natsort, scikit-learn

```bash
pip install -r requirements.txt
```

## Reproduce

```bash
# architecture / block-size / recover / (d,T) ablations
python -u code/run_paper_exps.py --stage all

# closed-loop timing (needs GPU)
python -u speed/time_graph_roundtrip.py
```

Existing CSVs under `results/` are skipped by the runners.

Large-scale BOSSbase / BOWS2 / UCID rates were measured with teacher-forcing prediction; reversible closed loop must use streaming on both sides. On the 13 classic 512×512 images, TF vs streaming bpp differs by &lt; 0.001.

## Main numbers (full-c128, d=16, T=33)

- 13-image TF mean **3.5859 bpp**, AAE **4.436**; full-image streaming **3.5856 bpp** / ~59 s
- Streaming tiles: S=128 → **3.5714 bpp / 14.7 s**; S=64 → **3.5509 / 7.2 s**
- BOSSbase **4.4963 bpp** (10000), BOWS2 **4.4012 bpp** (10000), UCID **4.2274 bpp** (1338)

## Checkpoints

| File | Role |
|------|------|
| `ckpt/relu96_full_c128.pth` | Main production model |
| `ckpt/relu96_k96.pth` | k=96 ablation |
| `ckpt/relu64.pth` | ReLU-64 ablation |
| `ckpt/gated64.pth` | Gated-64 ablation |
| `ckpt/dual_sl1.pth` | Dual Smooth-L1 ablation |

## Notes

- Datasets (`E:/lg/data/...` style paths in scripts) are **not** bundled; point local paths to your BOSSbase / BOWS2 / UCID / classic-image folders before running.
- This repository contains **code + weights + result tables only** (no manuscript).
