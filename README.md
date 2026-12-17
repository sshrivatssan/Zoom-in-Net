# Zoom-in-Net for Diabetic Retinopathy Grading

This PyTorch implementation of [Zoom-in-Net](https://arxiv.org/abs/1706.04372) predicts a diabetic retinopathy (DR) grade for each eye. It combines information from both eyes with a closer look at up to four regions per fundus image.

## Contents

- [Environment setup](#environment-setup)
- [Preparing the retinal images](#preparing-the-retinal-images)
- [Architecture](#architecture) · [Crop examples](#crop-examples)
- [Training and evaluation](#training-and-evaluation) · [Ensemble](#three-model-ensemble)
- [Results](#results) · [EyePACS](#eyepacs-grading) · [Messidor](#messidor-classification)
- [Original paper](#original-paper)

## Environment setup

Run the commands from the repository root in a Python virtual environment. Install the dependencies and inspect the training options.

```bash
python -m pip install -r requirements.txt
python src/train.py --stage mnet --help
```

## Preparing the retinal images

EyePACS provides the paired images for training Zoom-in-Net. Messidor lets us evaluate the trained network on images from a different collection.

| Image collection                                                                             | Role in the experiments                                                | Local image paths |
| -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ----------------- |
| [EyePACS on Kaggle](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/data) | Grading DR from 0 to 4 and training the normal vs. abnormal SVM        | `train/`, `test/` |
| [Original Messidor on ADCIS](https://www.adcis.net/en/third-party/messidor/)                 | Evaluating referable DR and distinguishing normal from abnormal images | `Messidor/`       |

### EyePACS labels and splits

Sign in to Kaggle and review the [Diabetic Retinopathy Detection competition rules](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules) before downloading the archives. Extract the original photographs into the folders above. Keep both CSV files at the repository root.

- `trainLabels.csv` provides grades for 35,126 training images.
- `retinopathy_solution.csv` identifies the split for each image in `test/`. The code reads the `Usage` column to select 10,906 public images for validation and 42,670 private images for testing.

### Messidor images and annotations

Complete the request form on the [ADCIS Messidor page](https://www.adcis.net/en/third-party/messidor/) to receive a download link. Extract the 12 subsets under `Messidor/`. The loader searches the subfolders for 1,200 TIFF images and 12 Excel workbooks, then matches each image to its grade by filename.

The loader keeps the original grades by default. Pass `--correct-grades` to apply the four corrections published by ADCIS.

*Messidor data kindly provided by the [Messidor program partners](https://www.adcis.net/en/third-party/messidor/).*

**Check the data before training**

```bash
python src/train.py --stage mnet --check-split
python src/messidor.py --mode check
```

## Architecture

![Zoom-in-Net architecture](images/Architecture.jpg)

*Zoom-in-Net overview from [Wang et al. (2017)](https://arxiv.org/abs/1706.04372).*

### M-Net · Whole-image grading

Inception-ResNet-v2 processes each 492 × 492 fundus image. A 1 × 1 convolution projects the backbone output to 1,024 channels on a 14 × 14 grid. Global average pooling produces one vector per eye. The classifier receives both vectors, with the target eye first and the fellow eye second.

### A-Net · Spatial attention

![A-Net spatial attention branch](images/A_Net.jpg)

A-Net learns a score map and an attention map for each of the five grades using image-level labels. Spatial softmax normalizes attention within each grade. Multiplying the two maps gives the gated responses used for grading and crop selection.

### C-Net · High-resolution crops

![Gated maps and selected retinal regions](images/C_Net.jpg)

For every eye, the algorithm searches the gated maps for grades 1–4 and selects up to four positive peaks. After each selection, it suppresses a 200 × 200 neighborhood on the 492 × 492 grid. This reduces repeated selections, although crops can still overlap.

C-Net extracts 384 × 384 patches from a 1,230 × 1,230 image. Inception-v3 encodes each patch. Max pooling across patches produces a feature vector that the classifier combines with M-Net’s paired-eye features.

### Crop examples

Each row shows one EyePACS image with the selected regions outlined, followed by the four patches passed to C-Net. The boxes are model selections, not clinical annotations.

| Eye · Grade | Overlay | Crop 1 | Crop 2 | Crop 3 | Crop 4 |
|---|:---:|:---:|:---:|:---:|:---:|
| [21435](images/21435/)<br>Left · 3 | ![21435 overlay](images/21435/21435_left_grade3_overlay.png) | ![21435 crop 1](images/21435/21435_left_grade3_crop_1.jpeg) | ![21435 crop 2](images/21435/21435_left_grade3_crop_2.jpeg) | ![21435 crop 3](images/21435/21435_left_grade3_crop_3.jpeg) | ![21435 crop 4](images/21435/21435_left_grade3_crop_4.jpeg) |
| [14319](images/14319/)<br>Left · 4 | ![14319 overlay](images/14319/14319_left_grade4_overlay.png) | ![14319 crop 1](images/14319/14319_left_grade4_crop_1.jpeg) | ![14319 crop 2](images/14319/14319_left_grade4_crop_2.jpeg) | ![14319 crop 3](images/14319/14319_left_grade4_crop_3.jpeg) | ![14319 crop 4](images/14319/14319_left_grade4_crop_4.jpeg) |
| [17265](images/17265/)<br>Right · 4 | ![17265 overlay](images/17265/17265_right_grade4_overlay.png) | ![17265 crop 1](images/17265/17265_right_grade4_crop_1.jpeg) | ![17265 crop 2](images/17265/17265_right_grade4_crop_2.jpeg) | ![17265 crop 3](images/17265/17265_right_grade4_crop_3.jpeg) | ![17265 crop 4](images/17265/17265_right_grade4_crop_4.jpeg) |
| [35639](images/35639/)<br>Left · 4 | ![35639 overlay](images/35639/35639_left_grade4_overlay.png) | ![35639 crop 1](images/35639/35639_left_grade4_crop_1.jpeg) | ![35639 crop 2](images/35639/35639_left_grade4_crop_2.jpeg) | ![35639 crop 3](images/35639/35639_left_grade4_crop_3.jpeg) | ![35639 crop 4](images/35639/35639_left_grade4_crop_4.jpeg) |

<details>
<summary>View score, attention and gated maps for all four examples</summary>

**21435 · Left eye · Grade 3**

![21435 score, attention and gated maps](images/21435/21435_left_grade3_maps.png)

**14319 · Left eye · Grade 4**

![14319 score, attention and gated maps](images/14319/14319_left_grade4_maps.png)

**17265 · Right eye · Grade 4**

![17265 score, attention and gated maps](images/17265/17265_right_grade4_maps.png)

**35639 · Left eye · Grade 4**

![35639 score, attention and gated maps](images/35639/35639_left_grade4_maps.png)

</details>

## Training and evaluation

The commands below assume that `train_492/` and `val_492/` contain the border-cropped 492 × 492 EyePACS images with their original image IDs. Keep the full-resolution files for crop extraction.

**1. Train M-Net and A-Net, then cache the crops.** A-Net learns from frozen M-Net features. The two trained networks select crop locations once so C-Net can reuse them across epochs.

```bash
python src/train.py --stage mnet --train-dir train_492 --test-dir val_492
python src/train.py --stage anet --train-dir train_492 --test-dir val_492
python src/crops.py
```

**2. Run the three training configurations.** Each command starts a separate experiment with the cached crops.

```bash
python src/train.py --stage cnet
python src/train.py --stage joint
python src/train.py --stage joint --anet-scale 0.1
```

The first command trains only C-Net. The next two fine-tune all three networks with different weights on A-Net’s scores. Training uses class-weighted cross-entropy and SGD with momentum.

**3. Evaluate on EyePACS.** Once all five checkpoints are available, compare the six configurations on the public and private splits. Both commands read the original images from `test/`.

```bash
python src/evaluate.py --split public
python src/evaluate.py --split private
```

**4. Evaluate on Messidor.** With the M-Net, A-Net and equal-weight joint checkpoints available, run the baseline and tune the SVM for both tasks.

```bash
python src/messidor.py --mode all
python src/tune.py --mode all
```

The first command saves features, predictions and evaluation plots under `outputs/messidor/`. The second command reuses the cached features to evaluate 24 combinations of C and gamma and select a decision threshold from validation scores.

### Three-model ensemble

[`src/ensemble.py`](src/ensemble.py) reuses the seed 42 checkpoints and crop cache from the earlier stages. It trains two additional models independently with seeds 123 and 2026. Each new model uses 10 M-Net epochs, 10 A-Net epochs and 3 joint fine-tuning epochs, with its own crop selections.

Run `check` to verify the data and seed 42 files. Use `run` to start or resume training. Once both models finish, the script evaluates the ensemble on the public split.

```bash
python src/ensemble.py check
python src/ensemble.py run
```

With all three models trained, evaluate either split without retraining.

```bash
python src/ensemble.py public
python src/ensemble.py private
```

The script saves per-image predictions and QWK scores under `outputs/independent_ensemble/`. If you already have crops elsewhere, pass the same `--crop-root` path to each command. See `python src/ensemble.py --help` for checkpoint and cache options.

## Results

These scores are from this implementation.

### EyePACS grading

Quadratic weighted kappa (QWK) measures agreement with the reference grades. The Kaggle public split served as validation and the private split as the test set.

| Configuration           | Validation QWK |   Test QWK |
| ----------------------- | -------------: | ---------: |
| M-Net                   |         0.7816 |     0.7722 |
| M-Net + A-Net           |         0.7743 |     0.7677 |
| Separate C-Net training |         0.7761 |     0.7688 |
| Joint fine-tuning       |         0.7753 |     0.7708 |
| Weighted training       |         0.7770 |     0.7718 |
| Weighted inference      |         0.7818 | **0.7737** |
| Three-model ensemble    |     **0.7846** |          — |

Weighted training scales A-Net’s logits by 0.1 during both training and inference. Weighted inference applies that factor only at evaluation using the ordinary joint checkpoint.

#### Ensemble results

Each model computes five grade probabilities using `softmax(M + 0.1 × A + C)`. For each eye, the ensemble averages the three probability vectors and predicts the grade with the highest mean probability.

| Model | Validation QWK |
| --- | ---: |
| Seed 42 | 0.7818 |
| Seed 123 | 0.7726 |
| Seed 2026 | 0.7786 |
| **Ensemble** | **0.7846** |

The ensemble improved validation QWK by 0.0028 over the best individual model. The dash indicates that the private test score for the ensemble has yet to be reported.

### Messidor classification

The frozen EyePACS model produces five class probabilities per image. For Messidor, the same photograph fills both eye inputs. An RBF-kernel SVM uses the five probabilities as features.

| Task                        | SVM      |   AUC | Accuracy |
| --------------------------- | -------- | ----: | -------: |
| Referable vs. non-referable | Baseline | 0.886 |    0.875 |
| Referable vs. non-referable | Tuned    | 0.893 |    0.875 |
| Normal vs. abnormal         | Baseline | 0.788 |    0.792 |
| Normal vs. abnormal         | Tuned    | 0.794 |    0.792 |

- **Referable DR** compares grades 2–3 with grades 0–1 using 10 outer folds and 5 inner folds for tuning. Each of the 13 documented duplicate pairs stays together during splitting.
- **Normal vs. abnormal** compares grade 0 with grades 1–3. The SVM is tuned and trained on EyePACS and tested on all 1,200 Messidor images.

## Original paper

Zhe Wang, Yanxin Yin, Jianping Shi, Wei Fang, Hongsheng Li and Xiaogang Wang. [Zoom-in-Net: Deep Mining Lesions for Diabetic Retinopathy Detection](https://arxiv.org/abs/1706.04372). MICCAI, 2017.


