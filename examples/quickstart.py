"""Calibrate on training data, then train one epoch with perturbed batches."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from AddNoise import AddNoise


def main():
    torch.manual_seed(42)
    x = torch.randn(128, 4)
    y = (x[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    layer = AddNoise(x, channelcapacity=1.0, channel_category="white").float()
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for inputs, labels in loader:
        optimizer.zero_grad()
        logits = model(layer(inputs))
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
    print(f"Finished one epoch; final batch loss = {loss.item():.4f}")


if __name__ == "__main__":
    main()
