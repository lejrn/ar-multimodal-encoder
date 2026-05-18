import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from encoder import ImageEncoder, ProjectionHead, PropEncoder


def test_image_encoder_output():
    enc = ImageEncoder(out_dim=64)
    imgs = torch.randn(8, 3, 32, 32)
    out = enc(imgs)
    assert out.shape == (8, 64)


def test_prop_encoder_output():
    enc = PropEncoder(in_dim=6, out_dim=64)
    props = torch.randn(8, 6)
    out = enc(props)
    assert out.shape == (8, 64)


def test_projection_head_output():
    head = ProjectionHead(in_dim=64, proj_dim=32)
    x = torch.randn(8, 64)
    out = head(x)
    assert out.shape == (8, 32)
    norms = out.norm(dim=1)
    assert torch.allclose(norms, torch.ones(8), atol=1e-5)
