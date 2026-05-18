import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from loss import nt_xent_loss


def test_loss_is_scalar():
    z1 = torch.randn(8, 32)
    z2 = torch.randn(8, 32)
    loss = nt_xent_loss(z1, z2, temperature=0.5)
    assert loss.shape == ()


def test_identical_pairs_give_lower_loss():
    z = torch.randn(8, 32)
    z_norm = z / z.norm(dim=1, keepdim=True)
    loss_identical = nt_xent_loss(z_norm, z_norm, temperature=0.5)

    z2_norm = torch.randn(8, 32)
    z2_norm = z2_norm / z2_norm.norm(dim=1, keepdim=True)
    loss_random = nt_xent_loss(z_norm, z2_norm, temperature=0.5)
    assert loss_identical < loss_random
