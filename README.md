# Crack Segmentation Project

This project explores binary crack segmentation using two U-Net variants in PyTorch:

- Attention U-Net
- Dilated U-Net

The full workflow is implemented in the notebook crack_segmentation.ipynb.

## Dataset

The notebook downloads the dataset directly from Kaggle using KaggleHub:

- Dataset: lakshaymiddha/crack-segmentation-dataset

The code dynamically resolves paths for train and test folders after download.

## Environment Requirements

Recommended:

- Python 3.10+
- GPU support (CUDA preferred; MPS fallback on Apple Silicon)

Main dependencies used in the notebook:

- torch
- torchvision
- albumentations
- kagglehub
- torchinfo
- scikit-learn
- numpy
- pandas
- matplotlib
- seaborn
- pillow
- tqdm

## Quick Start

1. Open crack_segmentation.ipynb in VS Code (or Jupyter).
2. Install dependencies (one-time):

```bash
pip install torch torchvision albumentations kagglehub torchinfo scikit-learn numpy pandas matplotlib seaborn pillow tqdm
```

3. Run notebook cells in order.

The notebook performs:

- data acquisition from Kaggle
- preprocessing and augmentations
- train/validation split and dataloading
- model setup (Attention U-Net and Dilated U-Net)
- Dice + BCE hybrid loss training with early stopping
- evaluation (Dice, F1, Precision, Recall)
- threshold sensitivity analysis
- RLE conversion and submission CSV generation

## Reproduce Submission Files Using Existing Weights

If you already have:

- best_crack_model_attention.pth
- best_crack_model_dilation.pth

You can skip full training and run only the cells for:

- environment setup and imports
- dataset download/path setup
- model class definitions
- loading trained models
- RLE submission generation

Output files:

- submission_attention_unet.csv
- submission_dilated_unet.csv

## Training Configuration (Notebook Defaults)

- image size: 448 x 448
- batch size: 4
- learning rate: 1.5e-4
- epochs: 100
- device: cuda if available, otherwise mps

## Notes

- The notebook includes a single-sample overfitting sanity check before full training.
- Validation metrics are computed after loading trained models to compare both architectures.
- Kaggle submission format uses run-length encoding (RLE) with columns: file, crack.
