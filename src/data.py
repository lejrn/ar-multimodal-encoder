import torch
from torch.utils.data import Dataset


class SyntheticRobotDataset(Dataset):
    """Paired (image_patch, joint_angles) samples."""

    def __init__(self, n: int = 2000, img_size: int = 32, joint_dim: int = 6, seed: int = 0):
        torch.manual_seed(seed)
        self.joints = torch.rand(n, joint_dim) * 2 - 1

        imgs = torch.zeros(n, 3, img_size, img_size)
        for i in range(n):
            cx = int((self.joints[i, 0].item() + 1) / 2 * (img_size - 1))
            cy = int((self.joints[i, 1].item() + 1) / 2 * (img_size - 1))
            color = (self.joints[i, 2:5] + 1) / 2
            for r in range(img_size):
                for c in range(img_size):
                    if (r - cy) ** 2 + (c - cx) ** 2 < 16:
                        imgs[i, :, r, c] = color
        self.imgs = imgs + torch.randn_like(imgs) * 0.02

    def __len__(self):
        return len(self.joints)

    def __getitem__(self, idx):
        return self.imgs[idx], self.joints[idx]
