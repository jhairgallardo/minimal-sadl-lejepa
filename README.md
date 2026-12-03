# Minimal SADL on LeJEPA

An unofficial PyTorch implementation of [SADL](https://arxiv.org/abs/2611.21596) (Supply And Demand Loss) for [LeJEPA](https://arxiv.org/abs/2511.08544) pretraining, with a ViT-S/16 encoder. SADL is added as one extra loss term, and its whole implementation is a single file of about 160 lines ([Section 1](#1-sadl-in-this-repo)).

SADL addresses a failure that the LeJEPA loss cannot see. A component shared by all samples of a batch can dominate the encoder output $H$, because the projector's batch normalization removes it before the loss. SADL penalizes $H$ directly whenever it supplies less sample variation than the projector output $Z$ demands. SADL itself is not specific to LeJEPA: the paper pairs it with several Demand Regularizers, in world models and in image pretraining.

**Results at a glance** (one seed per method):

- **Image case** (ImageNet-100, [Section 3](#3-image-case-imagenet-100)): SADL learns faster early, leading the online probe by 3–4 points over the first 50 epochs, and ends about tied with LeJEPA on linear probes (online probe 76.56 vs 76.88; linear transfer average 59.11 vs 59.33). With kNN, SADL is ahead on all 12 transfer datasets, by 2.2 points on average ([Section 5](#5-what-the-linear-probe-hides)).
- **Video case** (consecutive frames of one Walking Tours video, [Section 4](#4-video-case-walking-tours-venice)): without SADL, a shared component takes over the encoder output, reaching 91% of its energy early on and 45% at the end. SADL brings it down to 12% and doubles the effective rank. On transfer, it is slightly better with a linear probe (35.83 vs 35.39 on average) and ahead on all 12 datasets with kNN, by 2.6 points on average (4.8 when using only the final CLS token).

Both cases are evaluated on 12 transfer datasets with linear probes and kNN, and the image case also on ImageNet-100. The LeJEPA baseline follows [lejepa-imagenet100](https://github.com/jhairgallardo/lejepa-imagenet100). Official implementations: [galilai-group/lejepa](https://github.com/galilai-group/lejepa) and [zju3dv/SADL](https://github.com/zju3dv/SADL). License: CC BY-NC 4.0 ([LICENSE](LICENSE)).

## 1. SADL in this repo

Here is the whole change to LeJEPA:

```python
# jepa_models.py, LeJEPA.forward (abridged)
loss = (1 - self.lamb) * mse_loss + self.lamb * sigreg_loss  # LeJEPA
sadl_loss, sadl_stats = self.sadl(
    features.reshape(batch_size, num_views, -1),  # H: encoder output
    projections,                                  # Z: projector output
    sigreg_loss,                                  # D(Z)
    self.sigreg.zero_reference(batch_size),       # D(0)
)
loss = loss + self.sadl_coef * sadl_loss
```

The term compares the variation that $Z$ demands with the variation that $H$ can supply, and penalizes only a shortfall:

```python
# sadl.py, SADL.forward (abridged)
z = z.detach().float()  # sg(Z): the gradient reaches only H
demand_ratio = demand.detach().float() / demand_at_zero
q_reg = (1.0 - demand_ratio).clamp(0.0, 1.0)
q_exc, _ = excitation(z.mean(dim=1), self.gamma, eps)
q = torch.exp(  # demand
    (1.0 - self.alpha) * torch.log(q_reg + eps)
    + self.alpha * torch.log(q_exc + eps)
)
h_means = h.mean(dim=1)
k_exc, share_h = excitation(h_means, self.gamma, eps)
k_tr = transmission(
    h.flatten(0, 1), z.flatten(0, 1), self.gamma, self.rho, eps
)
k = torch.minimum(k_exc, k_tr)  # supply
loss = F.relu(torch.log(q + eps) - torch.log(k + eps)).square()
```

In the paper's notation, the loss is Eq. 10 with SIGReg as the Demand Regularizer:

$$L = (1-\lambda)\,L_{\text{pred}} + \lambda\,\text{SIGReg}(Z) + \lambda_S\,S\big(H, \text{sg}(Z)\big)$$

where $L_{\text{pred}}$ is the prediction loss (the mean squared distance of each view's projection to the mean over views), $H$ the encoder output (CLS token), $Z$ the projector output, $\lambda$ = `--lamb` and $\lambda_S$ = `--sadl_coef`. $S$ is computed in `sadl.py`:

| Term | Paper | Code |
| --- | --- | --- |
| Excitation $F_{\text{exc}}$ | Eq. 3 | `excitation` |
| Transmission $F_{\text{tr}}$ | Eqs. 4–5 | `transmission` |
| Regularizer readout $q_{\text{reg}} = \text{clip}(1 - D(Z)/D(0), 0, 1)$ | Eq. 6 | `SADL.forward`; $D(0)$ from `SIGReg.zero_reference` in `sigreg.py` |
| Demand $q$ (ε-smoothed, Appendix A) | Eq. 7 | `SADL.forward` |
| Supply $k = \min(k_{\text{exc}}, k_{\text{tr}})$ | Eq. 8 | `SADL.forward` |
| Supply Regularizer $S$ | Eq. 9 | `SADL.forward` |

With 2 views per image, the excitation terms use each image's mean over its views, and the transmission uses every view. The diagnostics logged under `train/sadl/` come from the same function.

`sadl.py` is 163 lines, including docstrings and diagnostics, with no learned parameters and no options beyond the paper's constants. In the official code, SADL is one of 15 modes of a general capacity-matching loss (`CanonicalCapacityMatching` in `regularizers.py`, about 770 lines with its helpers); we keep only the paper's mode. What this leaves out is listed in [Section 8](#8-differences-from-the-papers).

## 2. Setup

Create a conda environment named `sadl_example` with Python 3.11 and install the pinned packages (PyTorch builds for CUDA 12.8):

```bash
conda create -n sadl_example python=3.11
conda activate sadl_example
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Each script in `scripts/` activates `sadl_example` (change `conda_env` at its top to use another environment), runs from the repository root and writes to `results/`. Its settings are variables at the top: set the data paths there (`data_path`, `frames_dir`, `video` or `datasets_folder`) and, if needed, the number of GPUs (`devices`). The reported runs use 4 GPUs with 128 images each, a global batch of 512. Preparing the video frames also needs `ffmpeg` and `yt-dlp` (`conda install -c conda-forge ffmpeg` and `pip install yt-dlp`).

## 3. Image case (ImageNet-100)

We pretrain on ImageNet-100 for 400 epochs, with 2 views per image and batch size 512. Its 100 classes are the [CMC subset](https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt) listed in `splits/imagenet100.txt`, arranged as ImageFolder `train/` and `val/` directories. Set `data_path` in the script to your ImageNet-100 folder and `sadl_coef` to 0 (LeJEPA) or 0.01 (LeJEPA + SADL), then run:

```bash
bash scripts/run_pretrain_im100_vitsmall.sh
```

Checkpoints (every 50 epochs), `log.log` and TensorBoard logs go to `results/LeJEPA_im100_vit_small_patch16_224_V2[_SADL<sadl_coef>]/`.

### 3.1 Results

**Training curves.** Per-epoch averages from each run's `log.log`. LeJEPA logs the SADL statistics without optimizing them.

![Online probe](figures/im100_online_probe.png)

SADL leads the online probe by 3–4 points over the first 50 epochs; the gap closes around epoch 225.

![Encoder statistics](figures/im100_encoder.png)

$f_H$ is the fraction of the encoder output's energy that varies across the samples of a batch; 1 means no shared component. Without SADL, a shared component builds up and $f_H$ falls to 0.32. With SADL, $f_H$ stays above 0.85 after the first epoch, and the effective rank ends 1.5 times higher (87 vs 57, out of at most 127). Supply $k_{\text{exc}}$ stays below demand $q$, so the penalty is active throughout.

<details>
<summary>Losses</summary>

![Losses](figures/im100_losses.png)

The prediction and SIGReg losses are nearly identical. The SADL penalty $S$ ends at 0.005 with SADL and at 0.13 without it.

</details>

**ImageNet-100.** Final online probe and linear evaluation of the frozen encoders.

| Method | `sadl_coef` | Online probe | Linear (L-BFGS) |
| --- | --- | --- | --- |
| LeJEPA | 0 | **76.88** | **76.44** |
| LeJEPA + SADL | 0.01 | 76.56 | 76.18 |

The two methods end within 0.3 points: on ImageNet-100, whose batches are diverse, SADL's early lead does not carry to the end. This is consistent with the paper's image experiments, where most of the gain is early in training.

**Transfer.** Linear evaluation of the frozen encoders on 12 datasets (\* mean per-class accuracy; the others report top-1 accuracy).

| Method | CIFAR-10 | CIFAR-100 | Food-101 | Pets\* | Flowers102\* | Caltech101\* | Cars | Aircraft\* | DTD | SUN397 | MIT67 | CUB-200 | **Average** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeJEPA | **84.83** | 63.42 | **58.06** | 66.03 | 84.85 | **79.02** | 30.42 | 35.26 | **63.78** | **46.08** | **60.52** | 39.69 | **59.33** |
| LeJEPA + SADL | 84.47 | **64.30** | 57.42 | **66.38** | **85.36** | 77.39 | **31.66** | **36.21** | 62.02 | 45.67 | 58.28 | **40.19** | 59.11 |

SADL is 0.22 points lower on average: better on 6 datasets and worse on the other 6, most of all on MIT67 (−2.24). With one seed per method, this is a tie. With kNN, however, SADL is ahead on every dataset ([Section 5](#5-what-the-linear-probe-hides)).

## 4. Video case (Walking Tours, Venice)

**Why a video.** The shared component that SADL targets is most likely when the samples of a batch look alike, and ImageNet-100 is far from that regime. We therefore also pretrain on a 110-minute walk through Venice from the Walking Tours dataset of [DoRA](https://arxiv.org/abs/2310.08584), with batches of consecutive frames, the setting where [I Have a Stream](https://arxiv.org/abs/2609.40333) found that joint-embedding methods degrade the most.

Batch similarity, the mean cosine similarity between the features of different images in a batch, measures how alike the samples of a batch are: higher means less diverse. Consecutive Venice frames are more than 20 times as similar as ImageNet-100 images:

| Batch of 512 | Raw images | Training views |
| --- | --- | --- |
| ImageNet-100, random images | 0.020 ± 0.001 | 0.020 ± 0.001 |
| Venice, random frames (`shuffle`) | 0.448 ± 0.013 | 0.379 ± 0.012 |
| Venice, consecutive frames (`temporal`, used here) | 0.560 ± 0.055 | 0.482 ± 0.054 |

<details>
<summary>How batch similarity is measured</summary>

As in [I Have a Stream](https://arxiv.org/abs/2609.40333) (Appendix E.1), we average the cosine between the ℓ2-normalized [CLS] features of a frozen DINOv2-L over all pairs of different images in a batch. Values are mean ± std over 50 batches of 512 (our global batch), drawn by the training samplers (Venice at 3.75 fps). Raw images are resized and center-cropped to 224×224; training views are one augmented view per image (the ImageNet-100 augmentations, `ssl_view_transform` in `datasets_utils.py`).

</details>

### 4.1 Data and pretraining

We use the [Venice video](https://www.youtube.com/watch?v=fGX0Te6pFvk) of Walking Tours, listed in the official release [shawshankvkt/Walking_Tours](https://huggingface.co/datasets/shawshankvkt/Walking_Tours) (CC BY 4.0). Download it at 720p with [yt-dlp](https://github.com/yt-dlp/yt-dlp), then extract its frames:

```bash
yt-dlp -f "bv[height<=720][vcodec^=avc1]" -o venice.mp4 "https://www.youtube.com/watch?v=fGX0Te6pFvk"
bash scripts/run_video2frames.sh
```

`run_video2frames.sh` (set `video` in it) saves every 4th frame (≈15 fps) at 720p next to the video, in `venice_step4_720p/` (98,900 JPEGs, 16 GiB). Training uses every 4th of these (3.75 fps, as in I Have a Stream), 24,725 frames in total. With `--batch_mode temporal`, each global batch is 512 consecutive frames (about 2.3 minutes of walking) from a random start, 128 per GPU; `--batch_mode shuffle` draws random frames instead. An epoch has 126,689 frames, the size of ImageNet-100, so both cases make the same number of updates.

To pretrain, set `frames_dir` in the script to the frames folder and `sadl_coef` to 0 or 0.01, then run:

```bash
bash scripts/run_pretrain_video_vitsmall.sh
```

Outputs go to `results/LeJEPA_venicestep4720ptemporal_vit_small_patch16_224_V2[_SADL<sadl_coef>]/` (the frames folder name without underscores, plus the batch mode).

### 4.2 Results

**Training curves.** Made as in [Section 3.1](#31-results). The frames have no labels, so there is no online-probe curve.

![Encoder statistics](figures/venicestep4720ptemporal_encoder.png)

The shared component is much stronger than on ImageNet-100. Without SADL, $f_H$ falls to 0.09, meaning 91% of the encoder output's energy is shared across the batch; it recovers only to 0.55, and the effective rank declines late in training. With SADL, $f_H$ stays above 0.56 and ends at 0.88, and the effective rank ends twice as high (26.4 vs 13.5).

<details>
<summary>Losses</summary>

![Losses](figures/venicestep4720ptemporal_losses.png)

The prediction and SIGReg losses are nearly identical. Without SADL, $S$ climbs back to 0.67 late in training; with SADL, it stays near 0.03.

</details>

**Transfer.** Linear evaluation of the frozen encoders on 12 datasets (\* mean per-class accuracy; the others report top-1 accuracy).

| Method | CIFAR-10 | CIFAR-100 | Food-101 | Pets\* | Flowers102\* | Caltech101\* | Cars | Aircraft\* | DTD | SUN397 | MIT67 | CUB-200 | **Average** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeJEPA | 68.08 | 43.90 | 29.05 | 30.69 | 54.50 | 47.85 | 10.53 | **21.47** | **39.31** | 25.93 | **39.18** | 14.16 | 35.39 |
| LeJEPA + SADL | **68.47** | **44.31** | **29.49** | **31.57** | **55.73** | **50.34** | **11.01** | 21.11 | 38.67 | **26.08** | 36.42 | **16.72** | **35.83** |

Features from a single video are much weaker than from ImageNet-100 (an average of 35.39 vs 59.33 for LeJEPA). SADL is 0.44 points higher on average and better on 9 of the 12 datasets, most of all on CUB-200 (+2.56) and Caltech101 (+2.49); as in the image case, it is lower on MIT67 and DTD. This gain is larger than in the image case (−0.22), as expected if SADL matters more when batches are less diverse, but it is small next to the difference in the encoder statistics. With one seed per method, it may be within seed-to-seed variation. With kNN, the gain is clear ([Section 5](#5-what-the-linear-probe-hides)).

## 5. What the linear probe hides

The linear probe shows almost no difference between LeJEPA and LeJEPA + SADL, even though SADL clearly changes the encoder (Sections [3.1](#31-results) and [4.2](#42-results)). A likely reason is that a linear probe learns a weight for each feature dimension, which lets it compensate for a poorly shaped feature space. A k-nearest-neighbor (kNN) classifier cannot do this, because it compares raw cosine similarities. The table below gives SADL's average gain over LeJEPA on the 12 transfer datasets, with the number of datasets where SADL is better in parentheses (one seed per method):

| Evaluation | Features | Image case | Video case |
| --- | --- | --- | --- |
| Linear (L-BFGS) | concatenated | −0.22 (6/12) | +0.44 (9/12) |
| Linear (L-BFGS) | final CLS | −0.58 (3/12) | +0.94 (10/12) |
| kNN | concatenated | **+2.24 (12/12)** | **+2.59 (12/12)** |
| kNN | final CLS | **+2.83 (12/12)** | **+4.81 (12/12)** |

Using the same features as the linear probe, kNN puts SADL ahead on every transfer dataset in both cases. The gain is larger on video, and larger still when only the final CLS token is used, which is the layer SADL acts on. This suggests that LeJEPA's collapse is concentrated in its final layer: on video, adding the second-to-last block raises LeJEPA's average kNN accuracy from 25.26 to 28.14, but SADL's only from 30.07 to 30.73. On ImageNet-100 itself, the two image-case encoders are about tied with kNN (72.10 with SADL, 71.76 without).

<details>
<summary>kNN transfer results per dataset (concatenated features)</summary>

**Image case** (pretrained on ImageNet-100)

| Method | CIFAR-10 | CIFAR-100 | Food-101 | Pets\* | Flowers102\* | Caltech101\* | Cars | Aircraft\* | DTD | SUN397 | MIT67 | CUB-200 | **Average** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeJEPA | 77.17 | 53.30 | 38.64 | 49.45 | 67.06 | 66.09 | 13.79 | 19.10 | 56.91 | 33.49 | 44.33 | 17.01 | 44.70 |
| LeJEPA + SADL | **77.62** | **54.05** | **40.97** | **52.19** | **71.10** | **68.19** | **14.36** | **19.64** | **57.71** | **36.67** | **51.04** | **19.71** | **46.94** |

**Video case** (pretrained on Venice)

| Method | CIFAR-10 | CIFAR-100 | Food-101 | Pets\* | Flowers102\* | Caltech101\* | Cars | Aircraft\* | DTD | SUN397 | MIT67 | CUB-200 | **Average** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeJEPA | 64.43 | 36.28 | 18.69 | 23.39 | 41.09 | 36.92 | 9.90 | 14.63 | 33.72 | 19.38 | 30.37 | 8.88 | 28.14 |
| LeJEPA + SADL | **67.48** | **39.98** | **20.34** | **25.57** | **45.80** | **39.94** | **11.81** | **16.95** | **35.85** | **21.11** | **32.54** | **11.35** | **30.73** |

\* Mean per-class accuracy. All other datasets report top-1 accuracy.

</details>

## 6. Evaluation details

**Linear probe.** The features are the concatenated CLS tokens of the frozen encoder's last two blocks, as in LeJEPA, extracted once from $224\times224$ center crops. A logistic-regression classifier is fit on them with L-BFGS, with its L2 penalty chosen on a validation split; it is then refit on the training and validation data and evaluated once on the test set. This is the protocol of [Kornblith et al. (2019)](https://arxiv.org/abs/1805.08974), as used by [AugSelf](https://arxiv.org/abs/2111.09613) and [CASSLE](https://arxiv.org/abs/2306.06082); as in CASSLE, CUB-200 uses ten crops per training and validation image.

**kNN.** We use a weighted kNN classifier on the same features, as in [DINO](https://arxiv.org/abs/2104.14294): the $k$ training features most similar to a test feature (by cosine similarity) vote for their labels, each with weight $\exp(\text{similarity}/T)$. $k \in \{1, 3, 5, 10, 20, 50, 100, 200\}$ and $T \in \{0.02, 0.07, 0.2\}$ are chosen on the validation split; the test split is then evaluated once, with the training and validation splits together as the pool of neighbors. For CUB-200, the ten crops of each image are averaged into one feature.

Both evaluations use the concatenated features by default. To use only the final CLS token, set `features=last` in the scripts; the results then go to `results/linear_last/` and `results/knn_last/`.

Set `pretraining_data` (`im100` or `venicestep4720ptemporal`), `pretrain_sadl_coef` (both must match the pretraining run) and `datasets_folder` in the scripts, then run:

```bash
bash scripts/run_linear.sh
bash scripts/run_knn.sh
```

Both evaluate `model_epoch_399.pth` on ImageNet-100 and the 12 transfer datasets. Each accuracy is in the `Report:` line of `results/linear/<run>/<dataset>/<dataset>_lbfgs/log.log` or `results/knn/<run>/<dataset>/<dataset>_knn/log.log`. The datasets must be on disk, one folder each under `datasets_folder`; the fixed splits are in `splits/`.

<details>
<summary>Transfer datasets: folders and sources</summary>

| Dataset | Folder | Source | Expected contents |
| --- | --- | --- | --- |
| CIFAR-10 | `CIFAR10` | torchvision, `download=True` | `cifar-10-batches-py/` |
| CIFAR-100 | `CIFAR100` | torchvision, `download=True` | `cifar-100-python/` |
| Food-101 | `Food-101` | torchvision, `download=True` | `food-101/` |
| Pets | `oxford_pets` | [oxford_pets.zip](https://huggingface.co/zhengli97/prompt_learning_dataset/blob/main/oxford_pets.zip) | `oxford-iiit-pet/{images, annotations}` |
| Flowers102 | `oxford_flowers` | [oxford_flowers.zip](https://huggingface.co/zhengli97/prompt_learning_dataset/blob/main/oxford_flowers.zip) and [setid.mat](https://huggingface.co/datasets/cnak47/cv-datasets/resolve/main/setid.mat) | `flowers-102/{jpg, imagelabels.mat, setid.mat}` |
| Caltech101 | `caltech-101` | [caltech-101.zip](https://huggingface.co/zhengli97/prompt_learning_dataset/blob/main/caltech-101.zip) | `caltech101/101_ObjectCategories/` |
| Stanford Cars | `stanford_cars` | [stanford_cars.zip](https://huggingface.co/zhengli97/prompt_learning_dataset/blob/main/stanford_cars.zip) | `cars_train/`, `cars_test/`, `devkit/`, `cars_test_annos_withlabels.mat` |
| Aircraft | `fgvc_aircraft` | [fgvc_aircraft.zip](https://huggingface.co/zhengli97/prompt_learning_dataset/blob/main/fgvc_aircraft.zip) | `fgvc-aircraft-2013b/data/` |
| DTD | `dtd` | [dtd.zip](https://huggingface.co/zhengli97/prompt_learning_dataset/blob/main/dtd.zip) | `dtd/dtd/{images, labels}` |
| SUN397 | `sun397` | [sun397.zip](https://huggingface.co/zhengli97/prompt_learning_dataset/blob/main/sun397.zip) | `SUN397/`, `Training_01.txt`, `Testing_01.txt` |
| MIT67 | `MIT67` | [images](https://huggingface.co/datasets/zhangyun04/VLM-UB/tree/main/mit_indoor67), [TrainImages.txt](https://web.mit.edu/torralba/www/TrainImages.txt) and [TestImages.txt](https://web.mit.edu/torralba/www/TestImages.txt) | `Images/`, `TrainImages.txt`, `TestImages.txt` |
| CUB-200 | `CUB_200_2011` | [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) | `images/`, `images.txt`, `train_test_split.txt` |

For the three torchvision datasets, download each once into its folder, for example:

```bash
python -c "from torchvision.datasets import CIFAR10; CIFAR10('/path/to/datasets/CIFAR10', download=True)"
python -c "from torchvision.datasets import CIFAR100; CIFAR100('/path/to/datasets/CIFAR100', download=True)"
python -c "from torchvision.datasets import Food101; Food101('/path/to/datasets/Food-101', download=True)"
```

</details>

## 7. Repository layout

The entry points, each run by a script in `scripts/`, are `pretrain.py` (ImageNet-100, with an online probe), `pretrain_video.py` (video frames), `video2frames.py` (frame extraction), `transfer_linear.py` (linear evaluation) and `transfer_knn.py` (kNN evaluation). The model is in `jepa_models.py`, `sigreg.py` and `sadl.py`, data loading in `datasets_utils.py` and `datasets_video_utils.py`, and the fixed splits in `splits/`.

## 8. Differences from the papers

<details>
<summary>LeJEPA, SADL and the Walking Tours protocol</summary>

**LeJEPA**

- **Views.** 2 global $224\times224$ views and no local crops. The paper's default is 2 global and 6 local $96\times96$ views.
- **No weight averaging.** No SWA or teacher network. The paper lists SWA as optional and shows that it helps ViTs (Table 4).
- **Projector output.** 64 dimensions, which the paper found better than 512 for ViT-L (Table 1).

**SADL**

- **Image-mean variant.** As in the paper's image experiments, the excitation terms use the per-image means over views. The transmission uses every view; the paper does not say which samples it uses for images, and this is consistent with its Figure 4.
- **Finite-batch normalization.** We normalize the excitation with $m = \min(d, N-1)$, as in the paper's Equation 3. The released code uses $d\log(1+\gamma)$, which the paper calls the original normalization (Appendix I.5). The two differ when the batch is smaller than the feature dimension, as here (128 image means per GPU, 384 dimensions).
- **Weight.** The paper does not state $\lambda_S$ for images. We use 0.01, its default for the control experiments, where it was also the best of five weights.
- **Per-GPU statistics.** SADL's statistics use each GPU's local batch, as the paper does per task. SIGReg, and therefore $q_{\text{reg}}$, is pooled across GPUs.
- **One mode.** Only the paper's SADL. There are no excitation-only, transmission-only or other capacity variants, and no world-model code.
- **Demand Regularizer.** SIGReg only. The paper also tests VISReg, QQWorld and others.

**Walking Tours protocol**

- **DoRA.** DoRA trains on 8-frame clips decoded during training and tracks objects across them, and evaluates on ImageNet-1k. We train LeJEPA on single pre-extracted frames with the ImageNet-100 augmentations and evaluate with linear probes and kNN.
- **I Have a Stream.** We follow its frame rate and its batches of consecutive frames, but start each 512-frame window at a random frame instead of sliding through the video in order (with windows of 2048 frames, 75% of them dropped). It mainly evaluates by fine-tuning, and its WT++ dataset is not released.

</details>

## 9. Acknowledgments and citation

The LeJEPA loss, projector, online probe and SIGReg are adapted, with changes, from the minimal example of the official [LeJEPA implementation](https://github.com/galilai-group/lejepa) (CC BY-NC 4.0); the distributed SIGReg was inspired by [LeVLJEPA](https://github.com/MLO-lab/LeVLJEPA). SADL is reimplemented from the [SADL paper](https://arxiv.org/abs/2611.21596); its [official implementation](https://github.com/zju3dv/SADL) is MIT-licensed. The linear-evaluation protocol and transfer splits follow [AugSelf](https://arxiv.org/abs/2111.09613) and [CASSLE](https://arxiv.org/abs/2306.06082), which build on [Kornblith et al. (2019)](https://arxiv.org/abs/1805.08974), and the kNN evaluation follows [DINO](https://arxiv.org/abs/2104.14294). The Venice video comes from the Walking Tours dataset of [DoRA](https://arxiv.org/abs/2310.08584), and the frame rate and temporal batches follow [I Have a Stream](https://arxiv.org/abs/2609.40333).

If you use this code, please cite LeJEPA and SADL:

```bibtex
@misc{balestriero2025lejepaprovablescalableselfsupervised,
  title         = {{LeJEPA}: Provable and Scalable Self-Supervised Learning Without the Heuristics},
  author        = {Balestriero, Randall and LeCun, Yann},
  year          = {2025},
  eprint        = {2511.08544},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2511.08544}
}

@article{sun2026sadl,
  title         = {{SADL}: On the Demand-Supply Geometry of Representation Collapse},
  author        = {Sun, Junhan and Feng, Yigui and Liu, Mingzhe and Xu, Haoyan and
                   Ye, Lei and Han, Ziqi and Bai, Hanru and Zhang, Yanzhao and
                   Zhao, Hao and Zhang, Guofeng},
  journal       = {arXiv preprint arXiv:2611.21596},
  year          = {2026}
}
```

## 10. AI assistance disclosure

Parts of the code and this README were written with the help of Claude (Anthropic). All experiments were run by the author, and every reported number comes from those runs' logs.
