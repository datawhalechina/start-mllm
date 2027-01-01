"""在 CPU 上核对一次分类更新、视觉特征形状和重载输出。"""

import argparse
from io import BytesIO

import torch
from torch.utils.data import DataLoader, TensorDataset

from mini_vit import MiniViT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    torch.manual_seed(42)
    images = torch.zeros(2, 3, 32, 32)
    images[0, :, :, :16] = 1
    images[1, :, :16, :] = 1
    dataset = TensorDataset(images, torch.tensor([0, 1]))
    x, y = next(iter(DataLoader(dataset, batch_size=args.batch_size)))

    model = MiniViT()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model.head.weight.detach().clone()
    model.train()
    optimizer.zero_grad()
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    change = (model.head.weight.detach() - before).abs().max().item()
    assert change > 0, "检查分类头的梯度和优化器的更新步骤"

    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = MiniViT()
    restored.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
    model.eval()
    restored.eval()
    with torch.no_grad():
        outputs = (model.patch_embed(x), model.encode_sequence(x), model.forward_features(x), model(x))
        shapes = [tuple(t.shape) for t in outputs]
        batch = args.batch_size
        assert shapes == [(batch, 64, 4, 4), (batch, 17, 64), (batch, 16, 64), (batch, 4)]
        torch.testing.assert_close(outputs[-1], restored(x), rtol=0, atol=1e-6)
    print("卷积、含 CLS、连接器输入、分类分数", shapes)
    print(f"分类头最大变化 {change:.6f}，重载核对通过")


if __name__ == "__main__":
    main()
