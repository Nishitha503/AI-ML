# Assessment 1: CIFAR-10 Image Classification — Architecture, Regularisation, and Model Complexity

## 1. Dataset Partitioning & Experimental Protocol

All experiments use the standard **CIFAR-10** benchmark (`60,000` RGB images of size `32 × 32 × 3` across `10` classes: *aeroplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck*):

- **Training partition (`45,000` images):** Deterministically sampled via stratified splitting (`seed=42`, `4,500` images per class) from the `50,000`-image CIFAR-10 training set.
- **Validation partition (`5,000` images):** Remaining stratified `500` images per class, used to monitor generalisation, early overfitting, and architectural complexity trends.
- **Held-out Test partition (`10,000` images):** Kept strictly isolated throughout training, hyperparameter configuration, and Exercise 4 architecture exploration. Used solely for final evaluation in Exercises 1–3.
- **Normalisation:** Per-channel mean `(0.4918, 0.4825, 0.4468)` and standard deviation `(0.2471, 0.2435, 0.2617)` are computed exclusively on the `45,000`-image training split to prevent data leakage.
- **Controlled training setup:** Unless explicitly varied by an exercise (Dropout or Data Augmentation in Exercise 3; architecture in Exercise 4), every model is trained for **15 epochs**, mini-batch size **128**, **Cross-Entropy Loss** (`nn.CrossEntropyLoss`), and **Adam** (`lr = 1e-3`) with fixed seed `42` (`src/data.py`, `src/models.py`, `src/engine.py`, `run_experiments.py`).

---

## 2. Exercise 1: Multi-Layer Perceptron Classifier (13 Marks)

### Implementation Choices
- **Three trainable layers (`MLPClassifier`):**
  1. `Linear(3072 → 512)` + `ReLU` (`1,573,376` params)
  2. `Linear(512 → 256)` + `ReLU` (`131,328` params)
  3. `Linear(256 → 10)` (`2,570` params)
  - **Total trainable parameters:** **`1,707,274`**
- **Activation (`ReLU`):** Avoids sigmoid/tanh saturation and enables sparse, fast gradient propagation across dense layers.
- **Loss & Optimiser:** `CrossEntropyLoss` for 10-way classification paired with `Adam(lr=1e-3)` to adapt step sizes across layers with widely varying fan-in (`3072` vs `512` vs `256`).

### Results & Loss Curves

| Metric | Epoch 1 | Epoch 4 (Min Val Loss) | Epoch 15 (Final) |
| :--- | :---: | :---: | :---: |
| Training Loss | `1.6506` | `1.2434` | **`0.5277`** |
| Training Accuracy | `41.52%` | `56.26%` | **`81.26%`** |
| Validation Loss | `1.5357` | **`1.4291`** | `1.9681` |
| Validation Accuracy | `46.14%` | `49.74%` | **`52.98%`** |
| **Held-out Test Accuracy** | — | — | **`52.03%`** (`1.9520` test loss) |

![Exercise 1 MLP Training and Validation Loss](figures/ex1_mlp_loss.png)

### Critical Analysis
1. **Severe overfitting after Epoch 4–7:** Training loss drops steadily to `0.5277` (`81.26%` training accuracy), while validation loss hits its minimum at Epoch 4 (`1.4291`) and climbs sharply to `1.9681` by Epoch 15. Validation accuracy stalls between `51%` and `52.98%`, leaving a **`+29.23` percentage point (pp)** train–test generalisation gap (`81.26%` vs `52.03%`).
2. **Structural mismatch with natural images:** Flattening each `32 × 32 × 3` image into a 3,072-dimensional vector destroys 2D spatial neighbourhood relationships. Over `92%` of the MLP's parameters reside in the first `3072 → 512` projection, forcing the model to memorise pixel coordinates rather than translation-invariant local edges or object parts.

---

## 3. Exercise 2: Convolutional Neural Network Classifier (10 Marks)

### Implementation Choices
- **Three trainable layers (`BaselineCNN`):**
  1. `Conv2d(3 → 32, kernel_size=3, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` (`896` params; output `32 × 16 × 16`)
  2. `Conv2d(32 → 64, kernel_size=3, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` (`18,496` params; output `64 × 8 × 8`)
  3. `Flatten(4096)` + `Linear(4096 → 10)` (`40,970` params)
  - **Total trainable parameters:** **`60,362`** (**28.3× fewer** than the MLP).
- Trained with the exact same `45k/5k` split, `CrossEntropyLoss`, `Adam(lr=1e-3)`, `batch_size=128`, `epochs=15`, and `seed=42`.

### Comparative Results (MLP vs CNN)

| Classifier | Trainable Layers | Parameters | Final Train Loss | Final Train Acc | Final Val Loss | Best Val Acc | Final Test Acc | Best-Val Test Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | 3 (`Linear × 3`) | `1,707,274` | `0.5277` | `81.26%` | `1.9681` | `52.98%` (ep 15) | `52.03%` | `52.03%` (ep 15) |
| **CNN Baseline** | 3 (`Conv × 2 + Linear`) | **`60,362`** | **`0.3901`** | **`86.49%`** | **`0.9851`** | **`72.08%`** (ep 11) | **`70.09%`** | **`71.53%`** (ep 11) |

![Exercise 2 MLP vs CNN Comparison](figures/ex2_mlp_vs_cnn.png)

### Critical Analysis
1. **Superior accuracy with 96.5% fewer parameters:** Despite having **28.3× fewer parameters** (`60,362` vs `1,707,274`), the 3-layer CNN surpasses the MLP by **+18.06 pp** on final test accuracy (`70.09%` vs `52.03%`) and **+19.50 pp** at its best-validation checkpoint (`71.53%`), while halving final validation loss (`0.9851` vs `1.9681`).
2. **How convolutional operations improve image feature learning:**
   - **Local receptive fields:** `3 × 3` kernels capture spatially coherent primitives (oriented edges, corners, colour gradients) among neighbouring pixels.
   - **Weight sharing & translation equivariance:** Reusing the same small kernel across every spatial coordinate enforces translation equivariance and slashes parameter count, preventing the pixel-level memorisation seen in the MLP's dense input projection.
   - **Spatial hierarchy via pooling:** Two `MaxPool2d(2, 2)` stages progressively downsample feature maps (`32×32 → 16×16 → 8×8`), expanding effective receptive fields and building local shift invariance before the final linear decision boundary.

---

## 4. Exercise 3: Regularisation and Generalisation (17 Marks)

### Experimental Setup
Starting from the unchanged Exercise 2 `BaselineCNN` (`60,362` parameters), each regularisation method is evaluated independently under identical `45k/5k` splits, `Adam(lr=1e-3)`, `batch_size=128`, `15` epochs, and `seed=42`, followed by their combined configuration:
1. **Dropout (`p = 0.5`):** Applied to the `4,096`-dimensional flattened feature map immediately before `Linear(4096 → 10)` (which contains `40,970` of the `60,362` parameters = `67.9%`).
2. **Data Augmentation:** Per-image stochastic transformations applied exclusively to the 45,000 training images each batch: random horizontal flip (`p = 0.5`), small random rotations (`±10°`), and small random translations (`±10%` with reflection padding). Validation and test images remain unaugmented.

### Comparative Generalisation Table

| Configuration | Train Acc (Ep 15) | Final Test Acc (Ep 15) | Generalisation Gap (`Train − Test`) | Best Val Acc (Epoch) | Best-Val Test Acc | Final Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN Baseline (unchanged)** | `86.49%` | `70.09%` | `+16.40 pp` | `72.08%` (ep 11) | `71.53%` | `0.9851` |
| **CNN + Dropout (`p=0.5`)** | `74.91%` | **`74.41%`** | **`+0.50 pp`** | **`75.02%`** (ep 15) | **`74.41%`** | **`0.7258`** |
| **CNN + Data Augmentation** | `72.33%` | `72.40%` | `-0.07 pp` | `74.48%` (ep 12) | `73.32%` | `0.8227` |
| **CNN + Dropout + Augmentation** | `67.52%` | `72.47%` | `-4.95 pp` | `72.82%` (ep 15) | `72.47%` | `0.7984` |

![Exercise 3 Regularisation Comparison](figures/ex3_regularisation.png)

### Critical Analysis
1. **Baseline overfitting diagnosis:** Without regularisation, `BaselineCNN` memorises the training set (`86.49%` train vs `70.09%` test = **`+16.40 pp`** gap), with validation loss rising from `0.8385` (Epoch 6) to `0.9851` (Epoch 15).
2. **Why Dropout (`p=0.5`) provides the strongest benefit (`+4.32 pp` test accuracy):** Because `67.9%` of the CNN's parameters sit in the final dense `4096 → 10` head, co-adaptation of flattened spatial features is the primary overfitting mechanism. Zeroing `50%` of activations at training time forces redundant distributed cues across spatial locations, collapsing the train–test gap to **`+0.50 pp`**, lowering validation loss monotonically to **`0.7258`**, and reaching **`74.41%`** test accuracy.
3. **Why Data Augmentation helps generalisation (`+2.31 pp` final / `+3.23 pp` best-val) with slower convergence:** Flips, rotations, and translations expose the convolutional filters to transformed object poses, eliminating memorisation (`-0.07 pp` gap) and improving test accuracy to `72.40%` (`73.32%` at best-validation Epoch 12). However, fitting perturbed inputs is harder per gradient step, slowing training accuracy (`72.33%`) over 15 epochs.
4. **Why combining both has limited benefit over Dropout alone (`72.47%` vs `74.41%`):** On a compact `60K`-parameter 3-layer CNN trained for a fixed 15-epoch budget, stacking `p=0.5` Dropout with continuous geometric augmentation over-regularises optimisation—training accuracy reaches only `67.52%` (below its own `72.47%` test accuracy evaluated with dropout/augmentation disabled). Under higher model capacity or longer schedules (e.g., 40+ epochs), combining both would be beneficial; here it induces mild **underfitting**.

---

## 5. Exercise 4: Effect of Model Width and Depth (10 Marks)

### Experimental Setup
Using `ConfigurableCNN` (`3×3` conv + `ReLU` stages with `2×2` max pooling, `AdaptiveAvgPool2d(4, 4)`, and a linear classifier) under identical `45,000 / 5,000` train/validation partitions, `Adam(lr=1e-3)`, `batch_size=128`, `15` epochs, and `seed=42` (test set strictly untouched), we evaluate **six distinct variations**:

#### Width Variations (3 Conv Layers, Increasing Channel Widths)
| Model Variation | Conv Channels | Trainable Params | Final Train Loss | Final Train Acc | Best Val Acc (Epoch) | Final Val Acc | Final Val Loss | Total Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Width-Narrow (`W1`)** | `[16, 32, 64]` | `33,834` | `0.5696` | `80.48%` | `72.98%` (ep 14) | `71.78%` | `0.8397` | `642.8s` |
| **Width-Medium (`W2`)** | `[24, 48, 96]` | `68,026` | `0.3529` | `87.68%` | `74.76%` (ep 10) | `73.20%` | `0.8992` | `540.2s` |
| **Width-Wide (`W3`)** | `[32, 64, 128]` | `113,738` | `0.1680` | `94.26%` | **`75.80%`** (ep 7) | `74.50%` | `1.0618` | `901.6s` |

#### Depth Variations (2, 4, and 6 Conv Layers)
| Model Variation | Stage Layout | Trainable Params | Final Train Loss | Final Train Acc | Best Val Acc (Epoch) | Final Val Acc | Final Val Loss | Total Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth-2 (`D1`)** | `[[16], [32]]` | `10,218` | `0.8695` | `70.00%` | `68.30%` (ep 15) | `68.30%` | `0.9052` | `296.0s` |
| **Depth-4 (`D2`)** | `[[16,16], [32,32]]` | `21,786` | `0.7252` | `74.93%` | `72.76%` (ep 15) | `72.76%` | `0.7858` | `682.0s` |
| **Depth-6 (`D3`)** | `[[16,16], [32,32], [64,64]]` | `82,330` | `0.3818` | `86.47%` | **`75.60%`** (ep 10) | **`74.86%`** | `0.8137` | `863.7s` |

![Exercise 4 Width and Depth Summary](figures/ex4_width_depth.png)
![Exercise 4 Training Curves](figures/ex4_training_curves.png)

### Critical Analysis
1. **Diminishing returns and overfitting under width scaling:** Widening channels across `W1 → W2 → W3` increases parameter count by `3.36×` (`33,834 → 113,738`) and monotonically drives training loss down (`0.5696 → 0.3529 → 0.1680`). However, marginal peak validation accuracy gains diminish (`+1.78 pp` from `W1→W2`, then `+1.04 pp` from `W2→W3`), and `W3` begins overfitting early—reaching peak validation accuracy at Epoch 7 (`75.80%`, val loss `0.7261`) before validation loss rebounds sharply to `1.0618` while training accuracy climbs to `94.26%`.
2. **Depth scaling achieves superior parameter efficiency:** Increasing convolutional depth (`D1 → D2 → D3`) yields steep accuracy gains (`68.30% → 72.76% → 75.60%` best val acc). Crucially, in the parameter-complexity plot, the depth curve lies strictly above the width curve: **`Depth-6` (`82,330` params) virtually matches `Width-Wide`'s peak validation accuracy (`75.60%` vs `75.80%`) and achieves higher final validation accuracy (`74.86%` vs `74.50%`) with `27.6%` fewer parameters and substantially lower late-epoch overfitting (`0.8137` vs `1.0618` val loss)**.
3. **Training behaviour across complexity regimes:**
   - **Underfitting / capacity-limited (`Depth-2`):** With `10,218` parameters, training accuracy stops at `70.00%` and validation loss declines steadily to `0.9052` at Epoch 15 without overfitting (`+1.70 pp` train–val gap).
   - **Well-balanced regime (`Depth-4`, `Width-Narrow`):** `Depth-4` (`21,786` params) captures multi-layer local motifs cleanly, improving monotonically to `72.76%` val acc (`0.7858` val loss) with only a `+2.17 pp` train–val gap.
   - **High-capacity overfitting regime (`Width-Wide`, `Depth-6`):** Deeper and wider unregularised models converge much lower in training loss (`0.1680` and `0.3818`) and peak earlier in validation (`ep 7` and `ep 10`) before diverging, demonstrating that scaling architectural capacity must be paired with regularisation (as shown in Exercise 3) and normalisation for optimal generalisation.
