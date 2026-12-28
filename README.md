# Bone age from hand X-rays

A deep learning model that estimates a child's bone age from a hand X-ray and sex.

**Test error: 7.36 months (mean absolute error, 1,262 images).**

**Not for clinical use.**

## Results

| Model                                | Validation MAE (months) |
| ------------------------------------ | ----------------------- |
| Baseline (median age)                | 32.80                   |
| ResNet-50 + sex, 384 px, center crop | 8.39                    |
| ResNet-50 + sex, 384 px, padded      | 8.17                    |
| **ResNet-50 + sex, 512 px, padded**  | **7.75**                |

The final model was chosen on validation data, then scored on the test split: **7.36**.

| Test group  | MAE (months) | Images |
| ----------- | ------------ | ------ |
| Female      | 7.87         | 579    |
| Male        | 6.92         | 683    |
| 0-5 years   | 8.22         | 110    |
| 5-10 years  | 8.13         | 418    |
| 10-15 years | 6.67         | 674    |
| 15-20 years | 8.10         | 60     |

## Failure cases

Grad-CAM maps of the four best validation predictions focus on finger joints, knuckles
and the wrist. Among the four worst (errors of about 45 to 55 months) are an unusual
view, a very low contrast film and a very small hand in a large frame. These are
observations from a few images, not proven causes.

## Method

- Pretrained ResNet-50 image features joined with a small embedding of sex
- Images padded to a square, so fingertips and wrist are not cut off
- L1 loss, AdamW, cosine schedule, light rotation, shift and scale augmentation

## Reproduce

On Kaggle with a GPU and the
[RSNA Bone Age dataset](https://www.kaggle.com/datasets/kmader/rsna-bone-age):

```
pip install -r requirements.txt
python src/train.py --splits configs/splits.csv --mode pad --size 512
python src/evaluate.py --splits configs/splits.csv --checkpoint best.pt --mode pad --size 512 --split test
python src/gradcam.py --splits configs/splits.csv --checkpoint best.pt
```

The reported 512 px checkpoint is the best of the first 9 epochs of a 10 epoch schedule
(the run was stopped early).

## Limitations

- The splits are our own 80/10/10 division of the 12,611 training images, so scores are
  not directly comparable with the official challenge results.
- Tested on this dataset only. Performance on other hospitals or populations is unknown.

## Data

[RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pediatric-bone-age-challenge-2017),
non-commercial use. Images are not included in this repository.

Halabi et al., "The RSNA Pediatric Bone Age Machine Learning Challenge", Radiology, 2019.
