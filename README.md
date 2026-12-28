# Bone age from hand X-rays

Predicting a child's bone age from a hand X-ray with deep learning.

**Status:** first model trained. Not for clinical use.

## Data

[RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017)
(non-commercial use; images are not included here).

Halabi et al., "The RSNA Pediatric Bone Age Machine Learning Challenge",
Radiology, 2019.

## Results (validation set, 1,261 images)

| Model                                | MAE (months) |
| ------------------------------------ | ------------ |
| Baseline (median age)                | 32.80        |
| ResNet-50 + sex, 384 px, center crop | 8.39         |
| ResNet-50 + sex, 384 px, padded      | 8.17         |
| ResNet-50 + sex, 512 px, padded      | 7.75         |
