"""Deterministic, fixed-budget network training without access to evaluation data."""

import hashlib
import math
import os
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .networks import build_network, network_cost


def configure(device):
    torch.set_num_threads(1)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable. Use --device cpu or install the locked CUDA wheel."
            )
        major, minor = torch.cuda.get_device_capability()
        if f"sm_{major}{minor}" not in torch.cuda.get_arch_list():
            raise RuntimeError("This CUDA wheel does not list the GPU compute architecture")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch")
    return device


def _synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def state_digest(model):
    h = hashlib.sha256()
    for k, p in model.state_dict().items():
        h.update(k.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device).reshape(-1, 1, 8, 8) / 8 - 1


def learning_rate(epoch, plan):
    peak = plan["learning_rate"]
    warmup = plan["warmup_epochs"]
    if epoch <= warmup:
        return peak * epoch / warmup
    progress = (epoch - warmup) / (plan["epochs"] - warmup)
    low = plan["final_multiplier"]
    return peak * (low + (1 - low) * 0.5 * (1 + math.cos(math.pi * progress)))


def train_network(x, y, *, family, passes, seed, plan, device):
    """Return the final network, costs and training trace. No model selection."""
    train_seed = plan["seed_base"] + seed
    torch.manual_seed(train_seed)
    generator = torch.Generator().manual_seed(train_seed)
    order_hash = hashlib.sha256()
    costs = network_cost(family, passes)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build_network(family, passes)
    costs.update(training_seed=train_seed, init_sha256=state_digest(model))
    _synchronize(device)
    start = perf_counter()
    model.to(device).train()
    pixels = _tensor(x, device)
    target = torch.as_tensor(y, dtype=torch.long, device=device)
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=plan["learning_rate"],
        weight_decay=plan["weight_decay"],
        fused=(device == "cuda"),
    )
    epochs = []
    for epoch in range(1, plan["epochs"] + 1):
        rate = learning_rate(epoch, plan)
        for group in optim.param_groups:
            group["lr"] = rate
        order = torch.randperm(len(target), generator=generator)
        order_hash.update(order.numpy().tobytes())
        total = torch.zeros((), device=device)
        for ids in order.to(device).split(plan["batch_size"]):
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(pixels[ids]), target[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["clip_norm"])
            optim.step()
            total.add_(loss.detach() * len(ids))
        mean = float(total.item() / len(target))
        if not math.isfinite(mean):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
        epochs.append(dict(epoch=epoch, learning_rate=rate, train_loss=mean))
    _synchronize(device)
    costs.update(
        fit_seconds=perf_counter() - start,
        train_rows=len(y),
        epochs=plan["epochs"],
        steps=math.ceil(len(y) / plan["batch_size"]) * plan["epochs"],
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        device=device,
        order_sha256=order_hash.hexdigest(),
        state_sha256=state_digest(model),
    )
    return model.eval(), costs, epochs


@torch.inference_mode()
def predict_network(model, x, device):
    """Return all predictions to CPU before stopping the caller's timer."""
    predictions = []
    for start in range(0, len(x), 512):
        logits = model(_tensor(x[start : start + 512], device))
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite evaluation logits")
        predictions.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(predictions)
