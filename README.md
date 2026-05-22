# Odd-One-Out Vision Classifier

A compact deep learning project for **set-based anomaly detection in vision**: given a group of five 32x32 grayscale images, predict the index of the image that does not belong.

This project was developed for **McGill COMP551 Mini-Project 3** and framed as a Kaggle competition workflow.

## Problem Setup
- Input: a group of 5 grayscale images (shape `(5, 32, 32)`)
- Output: one class in `{0,1,2,3,4}` indicating the odd image
- Data: 3,000 training groups and 2,000 test groups (1,000 public labels)

## Approach
The model treats each sample as a **set reasoning** task rather than single-image classification.

- **Shared TinyEncoder (CNN)** maps each image to a 24D embedding
- **Pairwise branch** compares embedding differences across image pairs
- **Context branch** compares each image against the mean context of the other four
- **Fusion head** combines pairwise and context anomaly signals into final logits
- **Training** uses cross-entropy plus auxiliary metric regularization

## Key Techniques
- AdamW optimization with cosine LR scheduling
- Light augmentation and dropout regularization
- Test-time augmentation (image/index permutations)
- Checkpoint ensembling for stable final predictions
- Strict compactness constraint: **24,284 trainable parameters**

## Result
- Public Kaggle test accuracy reported in project writeup: **67.80%**

## Repository Contents
- `odd_one_out_model.ipynb`: full notebook with data loading, model, training, and inference
- `project_report.pdf`: methodology writeup and architecture discussion

## Reproducibility
1. Open `odd_one_out_model.ipynb`
2. Place dataset files in `datasets/` as expected by the notebook
3. Run cells end-to-end to train and generate submission CSV

## Contributors
- Williams Lendjoungou
- Aymane Radouane
- Nickolai Tsoukanov
