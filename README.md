# InformationControl

InformationControl provides `AddNoise`, a PyTorch module that adds Gaussian noise to feature vectors and images. Fit the module once on training data to calibrate the noise scale for a target channel capacity, measured in nats per sample. Each call then draws fresh noise for the input batch.

## Installation

```bash
python -m pip install "git+https://github.com/tanqiszu/InformationControl.git"
```

To install from a downloaded ZIP, extract it and run this command in the directory containing `pyproject.toml`.

```bash
python -m pip install .
```

The distribution name is `InformationControl`. In Python, use `from AddNoise import AddNoise`.

## Quick start

```python
import torch
from AddNoise import AddNoise

train_x = torch.randn(128, 4)  # 128 samples with four features each
noise = AddNoise(train_x, channelcapacity=1.0, channel_category="white").float()

batch = train_x[:16]
noisy_batch = noise(batch)
print(noisy_batch.shape)  # torch.Size([16, 4])
```

In a training loop, initialize `noise` before the first epoch and pass `noise(inputs)` to your model. You can also call `noise.perturb(inputs)` directly. Both calls return a new tensor with the same shape, device, and floating-point dtype as the input. For GPU training, move the fitted module to the training device and dtype once, for example with `noise.to(device=device, dtype=torch.float32)`.

## Train on CIFAR-10

This example trains a small classifier for one epoch with the natural channel. Install the package as described above, then install `torchvision` for the dataset loader.

```bash
python -m pip install torchvision
```

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from AddNoise import AddNoise

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_set = CIFAR10(root="./data", train=True, download=True, transform=ToTensor())
loader = DataLoader(train_set, batch_size=64, shuffle=True)

# Fit once on training images. The target is in nats per image.
noise = AddNoise(train_set, channelcapacity=100.0, channel_category="natural")
noise = noise.to(device=device, dtype=torch.float32)

model = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 16 * 16, 10),
).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

model.train()
for images, labels in loader:
    images, labels = images.to(device), labels.to(device)
    optimizer.zero_grad()
    logits = model(noise(images))  # Fresh noise for each batch; shape [B, 3, 32, 32].
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
```

Here `100.0` is an example capacity. Calibration uses all training images and forms a dense covariance matrix over 3,072 features. To try the personalized channel, replace the two lines that initialize and move `noise` with the following. Pixels in the selected patch receive four times the noise variance of the surrounding pixels.

```python
beta = torch.ones(3, 32, 32)
beta[:, 20:27, 8:24] = 4.0
noise = AddNoise(train_set, 100.0, "personalized", beta=beta).to(
    device=device, dtype=torch.float32
)
```

## Channel selection

| Channel | How noise is sampled |
| --- | --- |
| `natural` | Draws independent noise with the same variance for each input feature. |
| `white` | Draws noise in the eigenbasis of the empirical input covariance. Directions with greater input variance receive greater noise variance. The module rotates the noise back to the input coordinates before adding it. |
| `personalized` | Draws independent noise in the input coordinates. Each feature's noise variance is proportional to its weight in `beta`. |

For example, to give the fourth feature four times the noise **variance** of the first feature, use the training data and batch from the quick start above.

```python
weights = torch.tensor([1.0, 1.0, 1.0, 4.0])
noise = AddNoise(train_x, 1.0, "personalized", beta=weights)
noisy_batch = noise(batch)
```

## Parameters

| Parameter | Description |
| --- | --- |
| `train_data` | A tensor of shape `(N, *sample_shape)`, a dataset, or a batched data loader. For an `(inputs, labels)` pair, only the inputs are used. Calibration requires at least two samples. |
| `channelcapacity` | A positive, finite target in **nats per flattened sample**. The module uses the empirical training covariance to calibrate the noise scale. |
| `channel_category` | One of `"natural"` (default), `"white"`, or `"personalized"`. |
| `beta` | Required for `"personalized"`. Supply one positive, finite weight per feature, either in the original sample shape or in flattened feature order. Omit it for the other channels. |
| `batch_size` | Calibration batch size. Defaults to 128. A supplied data loader uses its own batch size. |
| `device` | Device used for calibration. Defaults to `"cpu"`. |

Use the same preprocessing and feature order for calibration and training. For a flattened sample with `d` features, calibration stores a dense `d × d` covariance matrix. Memory use therefore grows quadratically with the number of features.

## Example and tests

From the repository root, install the project in editable mode, run one epoch of classification on synthetic data, and run the test suite.

```bash
python -m pip install -e .
python examples/quickstart.py
python -m unittest discover -s tests -v
```

The tests cover training-loop integration, the effect of the capacity target on noise scale, and the empirical covariance of noise sampled from all three channels.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/AddNoise.py` | The PyTorch module and the legacy `InformationControl` interface |
| `examples/quickstart.py` | A runnable training example |
| `tests/test_addnoise.py` | Tests written with Python's `unittest` framework |
| `requirements.txt` | Runtime dependencies |
| `pyproject.toml` | Package metadata and build configuration |


## Citation

If you use InformationControl in your research, please cite the following paper.

Qi Tan, Qi Li, Yi Zhao, Zhuotao Liu, Xiaobing Guo, and Ke Xu. "Defending Against Data Reconstruction Attacks in Federated Learning: An Information Theory Approach." In *33rd USENIX Security Symposium (USENIX Security 24)*, pp. 325-342, 2024. [USENIX proceedings](https://www.usenix.org/conference/usenixsecurity24/presentation/tan)

```bibtex
@inproceedings{tan2024defending,
  author    = {Tan, Qi and Li, Qi and Zhao, Yi and Liu, Zhuotao and Guo, Xiaobing and Xu, Ke},
  title     = {Defending Against Data Reconstruction Attacks in Federated Learning: An Information Theory Approach},
  booktitle = {33rd USENIX Security Symposium (USENIX Security 24)},
  year      = {2024},
  pages     = {325--342},
  publisher = {USENIX Association},
  url       = {https://www.usenix.org/conference/usenixsecurity24/presentation/tan}
}
```

