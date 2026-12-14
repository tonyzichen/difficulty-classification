"""用小批量试题检查设备、输出形状、注意力掩码及两步梯度。"""

import argparse
from pathlib import Path

import torch
from torch import nn

from src.common import environment, get_device, set_seed, write_json
from src.experiments import experiment_configs
from src.models import build_model, load_shared_weights
from src.train import make_optimizer


def smoke():
    device = get_device()
    configs = experiment_configs(seed=42)
    set_seed(42)
    inputs = torch.tensor([[2, 10, 11, 13, 3], [2, 10, 3, 0, 0]], device=device)
    mask = inputs.ne(0)
    labels = torch.tensor([2, 1], device=device)
    textcnn = build_model({**configs["E1"]["model"], "vocab_size": 64, "pad_id": 0}).to(device)
    assert textcnn(inputs, mask).shape == torch.Size([2, 3])
    base_spec = configs["E2"]["model"].copy()
    base = build_model(base_spec, use_pretrained=True)
    attention = build_model({**base_spec, "attention": True})
    load_shared_weights(attention, base.state_dict())
    base, attention = base.to(device).eval(), attention.to(device).eval()
    with torch.inference_mode():
        torch.testing.assert_close(base(inputs, mask), attention(inputs, mask))
        states = torch.randn(2, 5, attention.attention_score.in_features, device=device)
        _, weights = attention.pool_attention(states, mask)
        assert torch.count_nonzero(weights[~mask]).item() == 0
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(2, device=device))

    attention.train()
    optimizer = make_optimizer(attention, configs["E3"])
    loss = nn.CrossEntropyLoss()
    optimizer.zero_grad(set_to_none=True)
    loss(attention(inputs, mask), labels).backward()
    optimizer.step()
    alpha = attention.alpha.detach().item()
    assert alpha != 0 and torch.isfinite(attention.alpha).item(), "第一次更新没有改变 alpha"
    optimizer.zero_grad(set_to_none=True)
    loss(attention(inputs, mask), labels).backward()
    gradient = attention.attention_score.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all().item()
    assert torch.count_nonzero(gradient).item() > 0, "第二次反传没有传到打分权重"
    return {**environment(device), "alpha_after_first_update": alpha,
            "attention_gradient_norm": gradient.detach().float().norm().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/smoke.json"))
    args = parser.parse_args()
    result = smoke()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f"冒烟检查通过，设备 {result['device']}，记录已保存到 {args.output}")


if __name__ == "__main__":
    main()
