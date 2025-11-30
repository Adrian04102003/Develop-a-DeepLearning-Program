# PyTorch Deep Learning Program: CIFAR-10 Image Classification

This project implements a basic Convolutional Neural Network (CNN) using **PyTorch** to classify images from the **CIFAR-10 dataset**. The CIFAR-10 dataset consists of 60,000 $32 \times 32$ color images across 10 classes (e.g., plane, car, bird, cat, deer, dog, frog, horse, ship, truck).

## Getting Started

Follow these steps to set up and run the deep learning program.

### Prerequisites

You must have **Python** installed. This project requires the following libraries:

| Library | Command | Notes |
| :--- | :--- | :--- |
| **PyTorch** | `pip install torch torchvision` | Required for model building and data handling. |

### Running the Program

1.  **Save the Code:** Save the Python code (the adapted CNN script) into a file named `deep_learn.py`.
2.  **Execute:** Run the script from your terminal:

    ```bash
    python deep_learn.py
    ```

The script will automatically perform the following actions:
* Download the **CIFAR-10 dataset** into a local `./cifar_data` directory.
* Initialize the `SimpleCNN` model, **Cross Entropy Loss**, and **Adam Optimizer**.
* Train the model for 3 epochs (default).
* Print the average training loss and test set accuracy after each epoch.

## Model Architecture (`SimpleCNN`)

The network is a straightforward CNN adapted for $32 \times 32$ color images:

* **Input Layer:** Expects 3-channel images (RGB).
* **Convolutional Blocks:** Two blocks, each consisting of:
    * `nn.Conv2d`: Feature extraction.
    * `torch.relu`: Non-linear activation.
    * `nn.MaxPool2d`: Spatial downsampling.
* **Flattening:** Converts the 3D feature maps (32 features $\times 8 \times 8$ dimensions) into a 1D vector.
* **Fully Connected Layer (`nn.Linear`):** Maps the features to the **10 output classes**.

### Data Transformation

The input images are preprocessed with standard normalization using the known mean and standard deviation for the CIFAR-10 dataset to ensure optimal training convergence:

* **Mean:** (0.4914, 0.4822, 0.4465)
* **Standard Deviation:** (0.2023, 0.1994, 0.2010)

## Example Output

A successful run will show decreasing loss and increasing accuracy over the epochs: