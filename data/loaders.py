from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100, MNIST


@dataclass
class Task:
    train_loader: DataLoader
    test_loader: DataLoader
    task_id: int
    classes: list[int]


class _FlattenedSubset(Dataset):
    """Subset of a vision dataset with images flattened to 1D."""

    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        x, y = self.dataset[self.indices[idx]]
        return x.view(-1), y


class _PermutedDataset(Dataset):
    """MNIST dataset with a fixed pixel permutation applied."""

    def __init__(self, dataset: Dataset, permutation: torch.Tensor | None):
        self.dataset = dataset
        self.permutation = permutation

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        x, y = self.dataset[idx]
        x = x.view(-1)
        if self.permutation is not None:
            x = x[self.permutation]
        return x, y


class SplitCIFAR100:
    """Split-CIFAR-100: 20 tasks × 5 classes, sequential."""

    def __init__(
        self,
        root: str = "./data/cifar100",
        num_tasks: int = 20,
        batch_size: int = 64,
        download: bool = True,
        num_workers: int = 0,
    ):
        self.num_tasks = num_tasks
        self.classes_per_task = 100 // num_tasks
        self.batch_size = batch_size
        self.num_workers = num_workers

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
            ),
        ])
        self.train_ds = CIFAR100(root, train=True, transform=transform, download=download)
        self.test_ds = CIFAR100(root, train=False, transform=transform, download=download)

        self._train_targets = torch.tensor(self.train_ds.targets)
        self._test_targets = torch.tensor(self.test_ds.targets)

    def __iter__(self):
        for task_id in range(self.num_tasks):
            start = task_id * self.classes_per_task
            end = start + self.classes_per_task
            classes = list(range(start, end))

            train_idx = ((self._train_targets >= start) & (self._train_targets < end)).nonzero(as_tuple=True)[0].tolist()
            test_idx = ((self._test_targets >= start) & (self._test_targets < end)).nonzero(as_tuple=True)[0].tolist()

            yield Task(
                train_loader=DataLoader(
                    _FlattenedSubset(self.train_ds, train_idx),
                    batch_size=self.batch_size, shuffle=True,
                    num_workers=self.num_workers,
                ),
                test_loader=DataLoader(
                    _FlattenedSubset(self.test_ds, test_idx),
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                ),
                task_id=task_id,
                classes=classes,
            )


class _ImageSubset(Dataset):
    """Subset of a vision dataset, images kept as-is (no flattening)."""

    def __init__(self, dataset: Dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]


class SplitCIFAR100Conv:
    """Split-CIFAR-100 for conv networks (images kept as 3×32×32)."""

    def __init__(
        self,
        root: str = "./data/cifar100",
        num_tasks: int = 20,
        batch_size: int = 64,
        download: bool = True,
        num_workers: int = 0,
    ):
        self.num_tasks = num_tasks
        self.classes_per_task = 100 // num_tasks
        self.batch_size = batch_size
        self.num_workers = num_workers

        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
            ),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
            ),
        ])
        self.train_ds = CIFAR100(root, train=True, transform=transform, download=download)
        self.test_ds = CIFAR100(root, train=False, transform=test_transform, download=download)

        self._train_targets = torch.tensor(self.train_ds.targets)
        self._test_targets = torch.tensor(self.test_ds.targets)

    def __iter__(self):
        for task_id in range(self.num_tasks):
            start = task_id * self.classes_per_task
            end = start + self.classes_per_task
            classes = list(range(start, end))

            train_idx = ((self._train_targets >= start) & (self._train_targets < end)).nonzero(as_tuple=True)[0].tolist()
            test_idx = ((self._test_targets >= start) & (self._test_targets < end)).nonzero(as_tuple=True)[0].tolist()

            yield Task(
                train_loader=DataLoader(
                    _ImageSubset(self.train_ds, train_idx),
                    batch_size=self.batch_size, shuffle=True,
                    num_workers=self.num_workers,
                ),
                test_loader=DataLoader(
                    _ImageSubset(self.test_ds, test_idx),
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                ),
                task_id=task_id,
                classes=classes,
            )


class _PreExtractedDataset(Dataset):
    """Dataset of pre-extracted feature vectors."""

    def __init__(self, features: torch.Tensor, targets: torch.Tensor):
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.features[idx], self.targets[idx].item()


class SplitCIFAR100ResNet:
    """Split-CIFAR-100 with frozen ResNet-18 feature extraction.

    Pre-computes 512-dim features once at init, then serves flat tensors.
    """

    def __init__(
        self,
        root: str = "./data/cifar100",
        num_tasks: int = 20,
        batch_size: int = 64,
        download: bool = True,
        num_workers: int = 0,
        device: str = "cpu",
    ):
        import torchvision.models as models

        self.num_tasks = num_tasks
        self.classes_per_task = 100 // num_tasks
        self.batch_size = batch_size
        self.num_workers = num_workers

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
            ),
        ])
        train_ds = CIFAR100(root, train=True, transform=transform, download=download)
        test_ds = CIFAR100(root, train=False, transform=transform, download=download)

        resnet = models.resnet18(weights="IMAGENET1K_V1")
        feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
        feature_extractor.eval()
        dev = torch.device(device)
        feature_extractor.to(dev)

        print("Extracting ResNet-18 features (train)...", end=" ", flush=True)
        self._train_features, self._train_targets = self._extract(
            train_ds, feature_extractor, dev, batch_size=256,
        )
        print(f"{self._train_features.shape[0]} samples")

        print("Extracting ResNet-18 features (test)...", end=" ", flush=True)
        self._test_features, self._test_targets = self._extract(
            test_ds, feature_extractor, dev, batch_size=256,
        )
        print(f"{self._test_features.shape[0]} samples")

        del feature_extractor, resnet

    @staticmethod
    @torch.no_grad()
    def _extract(dataset, model, device, batch_size=256):
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
        all_features = []
        all_targets = []
        for x, y in loader:
            feat = model(x.to(device)).view(x.size(0), -1).cpu()
            all_features.append(feat)
            all_targets.append(torch.tensor(y))
        return torch.cat(all_features), torch.cat(all_targets)

    def __iter__(self):
        for task_id in range(self.num_tasks):
            start = task_id * self.classes_per_task
            end = start + self.classes_per_task
            classes = list(range(start, end))

            train_mask = (self._train_targets >= start) & (self._train_targets < end)
            test_mask = (self._test_targets >= start) & (self._test_targets < end)

            yield Task(
                train_loader=DataLoader(
                    _PreExtractedDataset(
                        self._train_features[train_mask],
                        self._train_targets[train_mask],
                    ),
                    batch_size=self.batch_size, shuffle=True,
                    num_workers=self.num_workers,
                ),
                test_loader=DataLoader(
                    _PreExtractedDataset(
                        self._test_features[test_mask],
                        self._test_targets[test_mask],
                    ),
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                ),
                task_id=task_id,
                classes=classes,
            )


class PermutedMNIST:
    """Permuted-MNIST: N tasks with fixed pixel permutations."""

    def __init__(
        self,
        root: str = "./data/mnist",
        num_tasks: int = 10,
        batch_size: int = 64,
        download: bool = True,
        num_workers: int = 0,
        seed: int = 0,
    ):
        self.num_tasks = num_tasks
        self.batch_size = batch_size
        self.num_workers = num_workers

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        self.train_ds = MNIST(root, train=True, transform=transform, download=download)
        self.test_ds = MNIST(root, train=False, transform=transform, download=download)

        rng = torch.Generator().manual_seed(seed)
        self.permutations: list[torch.Tensor | None] = [None]
        for _ in range(num_tasks - 1):
            self.permutations.append(torch.randperm(784, generator=rng))

    def __iter__(self):
        for task_id in range(self.num_tasks):
            perm = self.permutations[task_id]
            yield Task(
                train_loader=DataLoader(
                    _PermutedDataset(self.train_ds, perm),
                    batch_size=self.batch_size, shuffle=True,
                    num_workers=self.num_workers,
                ),
                test_loader=DataLoader(
                    _PermutedDataset(self.test_ds, perm),
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                ),
                task_id=task_id,
                classes=list(range(10)),
            )
