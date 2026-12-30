"""Synthetic CPU checks for the fixed architecture and its execution cost."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from digits.networks import ConvNeXtBlock, TransformerBlock, _Repeat, build_network, network_cost


@pytest.fixture(scope="module", autouse=True)
def single_threaded_cpu():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("family", ["vit", "convnext"])
def test_same_seed_same_initial_weights(family):
    torch.manual_seed(42)
    one = build_network(family, 1)
    torch.manual_seed(42)
    two = build_network(family, 2)
    torch.testing.assert_close(one.state_dict(), two.state_dict(), rtol=0, atol=0)
    assert len(set(map(id, two.parameters()))) == len(two.state_dict())
    assert not any(isinstance(m, nn.Dropout) for m in two.modules())
    assert all(m.dropout == 0 for m in two.modules() if isinstance(m, nn.MultiheadAttention))
    with pytest.raises(ValueError, match="shape"):
        one(torch.zeros(1, 1, 4, 16))


@pytest.mark.parametrize(
    "family,passes,order,expected_macs",
    [
        ("vit", 1, [0, 1, 2, 3, 4, 5], 1_280_320),
        ("vit", 2, [0, 1, 2, 3, 4, 1, 2, 3, 4, 5], 2_132_288),
        ("convnext", 1, [0, 1, 2, 3, 4, 5], 1_919_712),
        ("convnext", 2, [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5], 3_751_392),
    ],
)
def test_execution_and_backward(family, passes, order, expected_macs):
    torch.manual_seed(7)
    model = build_network(family, passes)
    block_type = TransformerBlock if family == "vit" else ConvNeXtBlock
    blocks = [m for m in model.modules() if isinstance(m, block_type)]
    assert len(blocks) == 6
    weights = [tuple(block.parameters()) for block in blocks]
    calls, reductions = [], []
    macs = 0

    def observe(module, args, out):
        nonlocal macs
        if isinstance(module, block_type):
            out.retain_grad()
            calls.append((module, tuple(module.parameters()), out))
        elif isinstance(module, nn.Conv2d):
            macs += out.numel() * module.weight[0].numel()
            if module.stride == (2, 2):
                reductions.append(out.shape[-2:])
        elif isinstance(module, nn.Linear):
            macs += out.numel() * module.in_features
        elif isinstance(module, nn.MultiheadAttention):
            batch, length, _ = args[0].shape
            projections = module.in_proj_weight.numel() + module.out_proj.weight.numel()
            macs += batch * length * projections
            macs += 2 * batch * module.num_heads * length**2 * module.head_dim

    for module in model.modules():
        module.register_forward_hook(observe)
    images = torch.rand(3, 1, 8, 8)
    logits = model(images)
    assert logits.shape == (3, 10)
    assert reductions == [(4, 4)]
    logits.square().mean().backward()

    def has_gradient(tensor):
        grad = tensor.grad
        return grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0

    assert all(has_gradient(p) for p in model.parameters())
    assert len(calls) == len(order)
    for (module, params, output), index in zip(calls, order, strict=True):
        assert module is blocks[index]
        assert all(a is b for a, b in zip(params, weights[index], strict=True))
        if family == "vit":
            assert output.shape == (3, 16, 32)
        else:
            assert output.shape == ((3, 24, 8, 8) if index < 3 else (3, 48, 4, 4))
        assert has_gradient(output)

    before = torch.get_rng_state()
    cost = network_cost(family, passes)
    assert torch.equal(before, torch.get_rng_state())
    assert cost["parameters"] == sum(p.numel() for p in model.parameters())
    assert cost["block_calls"] == len(calls)
    assert cost["macs"] * len(images) == macs == expected_macs * len(images)


@pytest.mark.parametrize("family", ["vit", "convnext"])
def test_shared_gradients_equal_sum_of_untied_passes(family):
    torch.manual_seed(971)
    shared = build_network(family, 2).double()
    single = build_network(family, 1).double()
    single.load_state_dict(shared.state_dict())

    # Construct the same depth with an independent copy of each repeated group.
    layers, second = [], {}
    for layer in single.children():
        layers.append(layer)
        if isinstance(layer, _Repeat):
            clone = deepcopy(layer)
            layers.append(clone)
            second.update(zip(layer.parameters(), clone.parameters(), strict=True))
    assert second and all(p is not q for p, q in second.items())
    untied = nn.Sequential(*layers)

    images = torch.rand(4, 1, 8, 8, dtype=torch.float64)
    images[0].zero_()
    images[1].fill_(1)
    other = images.clone().requires_grad_()
    logits, reference = shared(images.requires_grad_()), untied(other)
    torch.testing.assert_close(logits, reference, rtol=1e-12, atol=1e-12)
    upstream = torch.randn_like(logits)
    logits.backward(upstream)
    reference.backward(upstream)
    torch.testing.assert_close(images.grad, other.grad, rtol=1e-12, atol=1e-12)
    for tied, first in zip(shared.parameters(), single.parameters(), strict=True):
        expected = first.grad + second[first].grad if first in second else first.grad
        torch.testing.assert_close(tied.grad, expected, rtol=1e-12, atol=1e-12)


def test_unique_parameter_budget():
    vit = network_cost("vit", 1)["parameters"]
    convnext = network_cost("convnext", 1)["parameters"]
    assert (vit, convnext) == (77_290, 78_586)
    assert abs(convnext / vit - 1) < 0.05


@pytest.mark.parametrize(
    "family,passes", [("other", 1), ("vit", 0), ("convnext", 3), ("vit", True), ("vit", 1.0)]
)
def test_invalid_specs(family, passes):
    for function in (build_network, network_cost):
        with pytest.raises(ValueError):
            function(family, passes)
