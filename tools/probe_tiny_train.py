"""
probe_tiny_train.py - a fixed tiny training job, used only to compare machine speed (no project data, no dataset).

What it does: builds 5,000 RANDOM 28x28 RGB tensors with random labels (9 classes), trains a small CNN for 2 epochs
(batch 64, CPU) and prints the seconds each epoch took. Random data means there is nothing to learn; only the speed matters.
Run on the Mac and inside the hosted agent's container; compare the "seconds_per_epoch" lines.
"""
import time

import torch
import torch.nn as nn

torch.manual_seed(0)
images = torch.rand(5000, 3, 28, 28)
labels = torch.randint(0, 9, (5000,))
model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
    nn.Flatten(), nn.Linear(128, 9))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, device cpu")
for epoch in (1, 2):
    start = time.time()
    order = torch.randperm(5000)
    for first in range(0, 5000, 64):
        batch = order[first:first + 64]
        loss = nn.functional.cross_entropy(model(images[batch]), labels[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"seconds_per_epoch epoch={epoch} {time.time() - start:.2f}")
