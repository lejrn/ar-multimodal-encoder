import torch
from torch.utils.data import DataLoader

from data import SyntheticRobotDataset
from encoder import ImageEncoder, ProjectionHead, PropEncoder
from loss import nt_xent_loss

EMBED_DIM = 128
PROJ_DIM = 64
JOINT_DIM = 6
EPOCHS = 100
BATCH = 64
LR = 1e-3
TEMPERATURE = 0.1


def train():
    dataset = SyntheticRobotDataset(n=2000)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True, drop_last=True)

    img_enc = ImageEncoder(out_dim=EMBED_DIM)
    prop_enc = PropEncoder(in_dim=JOINT_DIM, out_dim=EMBED_DIM)
    img_head = ProjectionHead(in_dim=EMBED_DIM, proj_dim=PROJ_DIM)
    prop_head = ProjectionHead(in_dim=EMBED_DIM, proj_dim=PROJ_DIM)

    params = (
        list(img_enc.parameters())
        + list(prop_enc.parameters())
        + list(img_head.parameters())
        + list(prop_head.parameters())
    )
    opt = torch.optim.Adam(params, lr=LR)

    for epoch in range(EPOCHS):
        total = 0.0
        for imgs, joints in loader:
            z_img = img_head(img_enc(imgs))
            z_prop = prop_head(prop_enc(joints))
            loss = nt_xent_loss(z_img, z_prop, temperature=TEMPERATURE)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if epoch % 20 == 0:
            print(f"epoch {epoch:3d}  loss={total / len(loader):.4f}")

    torch.save({"img_enc": img_enc.state_dict(), "prop_enc": prop_enc.state_dict()}, "encoders.pt")
    print("Saved encoders.pt")


if __name__ == "__main__":
    train()
