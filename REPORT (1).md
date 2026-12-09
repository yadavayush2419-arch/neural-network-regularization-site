# Regularization Experiments: Report

## Setup
- Dataset: scikit-learn digits (1797 images, 64 features, 10 classes).
- Split: stratified 60 / 20 / 20 train / validation / test; scaler fit on train only.
- Model: MLP (256, 256), ReLU, Adam (lr=0.001), batch size 64, up to 150 epochs.
- Regularization strength chosen on validation loss only: dropout p=0.4, L2 weight decay=0.001.
- Early stopping: patience 10 on validation loss, best weights restored.
- Final numbers are mean ± std over 5 seeds (each seed re-splits the data).

## Tuning (validation loss, seed 0)
| technique   |   dropout |   weight_decay |   val_loss |
|:------------|----------:|---------------:|-----------:|
| dropout     |    0.2000 |         0.0000 |     0.1383 |
| dropout     |    0.4000 |         0.0000 |     0.1380 |
| dropout     |    0.6000 |         0.0000 |     0.1491 |
| l2          |    0.0000 |         0.0001 |     0.0959 |
| l2          |    0.0000 |         0.0010 |     0.0842 |
| l2          |    0.0000 |         0.0100 |     0.1206 |

## Test results
| model             |   test_acc_mean |   test_acc_std |   test_loss_mean |   test_loss_std |   epochs_run |
|:------------------|----------------:|---------------:|-----------------:|----------------:|-------------:|
| Baseline          |          0.9761 |         0.0050 |           0.1359 |          0.0938 |     150.0000 |
| Dropout (p=0.4)   |          0.9789 |         0.0037 |           0.2032 |          0.2105 |     150.0000 |
| L2 (wd=0.001)     |          0.9767 |         0.0058 |           0.0807 |          0.0237 |     150.0000 |
| Early stopping    |          0.9739 |         0.0037 |           0.1057 |          0.0620 |      26.8000 |
| Dropout + L2 + ES |          0.9733 |         0.0015 |           0.0949 |          0.0259 |      30.8000 |

## Findings
- **Overfitting diagnosis:** the baseline reaches ~0 training loss and 100% training accuracy, while its validation loss bottoms out within the first ~15 epochs and then climbs steadily (see learning_curves.png).
- **Accuracy:** all variants land within about one standard deviation of each other (baseline 0.9761 ± 0.0050; highest mean: Dropout (p=0.4) at 0.9789). This dataset is easy, so accuracy cannot separate the techniques reliably.
- **Loss (calibration) is where regularization shows:** L2 weight decay gave the lowest test loss (0.0807 vs. baseline 0.1359) and was the only technique whose validation loss stayed flat for all 150 epochs.
- **Dropout alone did not help:** with no early stopping its validation loss rose faster than the baseline's, and its test loss is worse. The training set is small enough that the network still memorizes it, so dropout needs to be paired with L2 or early stopping.
- **Early stopping** matched the baseline's best validation loss using ~27 epochs instead of 150 (about 5x less compute) and cut test loss versus the baseline. Combining dropout + L2 + early stopping gave a similar test loss with the lowest accuracy variance across seeds, but not a clear win over L2 alone.
- **Recommendation for this task:** L2 weight decay (wd=1e-3), optionally with early stopping as a safeguard and to save compute.
- **Caveats:** hyperparameters were tuned on one seed and a coarse grid; differences in test accuracy are within noise, so conclusions rest mainly on the loss curves.
