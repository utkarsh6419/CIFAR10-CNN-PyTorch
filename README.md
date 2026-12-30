# CIFAR-10 image classification with PyTorch

A three-block convolutional neural network classifies 32 × 32 RGB images into ten categories. The saved notebook run classified **7,471 of 10,000 test images correctly (74.71%)**.

[View the notebook](CNN_for_CIFAR10.ipynb) · [Run in Google Colab](https://colab.research.google.com/github/utkarsh6419/CIFAR10-CNN-PyTorch/blob/main/CNN_for_CIFAR10.ipynb) · [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

## Results

Training loss fell from **0.7556** to **0.1135** across the ten logged epochs. Each point shows the mean of that epoch’s batch losses.

![Training cross-entropy loss drops at every logged epoch, from 0.7556 to 0.1135](docs/training-loss.svg)

The notebook records one test accuracy after training. It does not track validation loss, so the curve alone cannot show which epoch generalizes best. The original run used random initialization and shuffled batches without a fixed seed. Results will vary across runs.

## Run the notebook

**Google Colab** — Open the [Colab notebook](https://colab.research.google.com/github/utkarsh6419/CIFAR10-CNN-PyTorch/blob/main/CNN_for_CIFAR10.ipynb) and choose **Runtime → Run all**. The code runs on a CPU.

**Local setup** — Use Python 3.11 or 3.12 and Git. From a terminal, create an isolated environment.

```bash
git clone https://github.com/utkarsh6419/CIFAR10-CNN-PyTorch.git
cd CIFAR10-CNN-PyTorch
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run

```bash
python -m pip install -r requirements.txt
python -m jupyterlab CNN_for_CIFAR10.ipynb
```

In JupyterLab, choose **Run → Run All Cells**. On the first run, [Torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html) downloads CIFAR-10 into `./data/`. Later runs reuse those files. The repository includes the recorded outputs and no trained weights. Restart the kernel before a fresh experiment so training starts from a new model.

## Model

Each block applies a 3 × 3 convolution with padding 1, a ReLU activation and 2 × 2 max pooling. Pooling halves the width and height at each stage.

| Stage | Output per image | Trainable parameters |
| --- | --- | ---: |
| RGB input | 3 × 32 × 32 | 0 |
| Convolution block 1 | 32 × 16 × 16 | 896 |
| Convolution block 2 | 64 × 8 × 8 | 18,496 |
| Convolution block 3 | 128 × 4 × 4 | 73,856 |
| Flatten | 2,048 | 0 |
| Linear + ReLU | 256 | 524,544 |
| Linear classifier | 10 scores | 2,570 |
| **Total** | | **620,362** |

## Training and evaluation

- **Dataset** — 50,000 training images and 10,000 test images. The classes are airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.
- **Preprocessing** — Convert images to tensors and normalize each channel to [−1, 1] using a mean and standard deviation of 0.5.
- **Training** — Shuffle the training split and run ten epochs with a batch size of 64, cross-entropy loss and Adam at a learning rate of 0.001.
- **Evaluation** — Disable gradient tracking, select the highest-scoring class for each test image and calculate the percentage of correct predictions.

## Next experiment

Reserve a validation split from the training images, then compare the current model with one trained using random crops and horizontal flips. Use validation accuracy to select the checkpoint before evaluating it on the test set.

## Credits

**Project by [Utkarsh](https://github.com/utkarsh6419)**

CIFAR-10 was created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. See Alex Krizhevsky, [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), 2009, chapter 3.
