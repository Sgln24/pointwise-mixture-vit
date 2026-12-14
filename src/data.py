"""CIFAR-100 loaders with a FIXED train/validation split (independent of the run seed).

The test set is returned separately and must only be evaluated once, after the protocol is frozen
(train.py does this only with --final_test).
"""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN, STD = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)


def get_loaders(root="./data", batch_size=128, workers=2, fake=False, val_size=5000, split_seed=12345):
    train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    if fake:  # tiny random data for smoke tests (no download)
        full_aug = datasets.FakeData(size=640, image_size=(3, 32, 32), num_classes=100, transform=train_tf)
        full_eval = datasets.FakeData(size=640, image_size=(3, 32, 32), num_classes=100, transform=eval_tf)
        test = datasets.FakeData(size=128, image_size=(3, 32, 32), num_classes=100, transform=eval_tf)
        val_size = 64
    else:
        full_aug = datasets.CIFAR100(root, train=True, download=True, transform=train_tf)
        full_eval = datasets.CIFAR100(root, train=True, download=True, transform=eval_tf)
        test = datasets.CIFAR100(root, train=False, download=True, transform=eval_tf)
    n = len(full_aug)
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n, generator=g).tolist()
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available())
    train = DataLoader(Subset(full_aug, train_idx), batch_size=batch_size, shuffle=True, drop_last=True, **kw)
    train_eval = DataLoader(Subset(full_eval, train_idx), batch_size=256, shuffle=False, **kw)
    val = DataLoader(Subset(full_eval, val_idx), batch_size=256, shuffle=False, **kw)
    test = DataLoader(test, batch_size=256, shuffle=False, **kw)
    return train, val, train_eval, test
