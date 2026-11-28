"""Paired pilot of matched pairwise margins in algorithmic training."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


STATES, OPERATORS = 11, 8
BOS, SEP, PAD = STATES + 3 * OPERATORS + np.arange(3)
VOCAB = int(PAD + 1)


def make_task(seed):
    rng = np.random.default_rng(seed)
    tables = np.array([
        [rng.permutation(STATES) for _ in range(OPERATORS)] for _ in range(3)
    ])
    triples = np.array(list(itertools.product(range(OPERATORS), repeat=3)))
    a, b, c = triples.T
    block = (a // 4 ^ b // 4 ^ c // 4) == 0
    diffuse = (a + b + c) % OPERATORS < 4
    for mask in (block, diffuse):
        for first, second in itertools.combinations(range(3), 2):
            counts = np.bincount(
                triples[mask, first] * OPERATORS + triples[mask, second],
                minlength=OPERATORS**2,
            )
            assert np.all(counts == 4)
    first = tables[0, a]
    second = tables[1, b[:, None], first]
    third = tables[2, c[:, None], second]
    assert len(np.unique(third, axis=0)) == len(triples)
    shorter = {tuple(range(STATES)), *map(tuple, tables.reshape(-1, STATES))}
    for left, right in itertools.combinations(range(3), 2):
        for transition in tables[left]:
            shorter.update(map(tuple, tables[right][:, transition]))
    assert shorter.isdisjoint(map(tuple, third))
    multi = np.full((len(triples), STATES, 9), PAD, dtype=np.int64)
    multi[:, :, 0] = BOS
    multi[:, :, 1] = np.arange(STATES)
    multi[:, :, 2:5] = (triples + STATES + OPERATORS * np.arange(3))[:, None, :]
    multi[:, :, 5] = SEP
    multi[:, :, 6:] = np.stack((first, second, third), axis=-1)
    atoms = np.full((3, OPERATORS, STATES, 9), PAD, dtype=np.int64)
    atoms[..., 0] = BOS
    atoms[..., 1] = np.arange(STATES)
    atoms[..., 2] = (STATES + np.arange(3 * OPERATORS)).reshape(3, OPERATORS, 1)
    atoms[..., 5] = SEP
    atoms[..., 6] = tables
    return multi, atoms.reshape(-1, 9), block, diffuse


def support_mask(block, diffuse, arm, seed):
    if arm == "block" or arm == "diffuse":
        return block if arm == "block" else diffuse
    a, b, c = np.indices((OPERATORS,) * 3).reshape(3, -1)
    cube = (a % 4) * 16 + (b % 4) * 4 + c % 4
    distinct = np.unique(cube[block != diffuse])
    assert len(distinct) == 40
    order = np.random.default_rng(30000 + seed).permutation(distinct)
    switch = np.isin(cube, order[:int(arm.split("_")[1])])
    mask = np.where(switch, diffuse, block)
    for axis in range(3):
        assert np.all(mask.reshape((OPERATORS,) * 3).sum(axis=axis) == 4)
    return mask


def effective_ranks(mask):
    support = (2 * mask.astype(float) - 1).reshape((OPERATORS,) * 3)
    result = []
    for axis in range(3):
        matrix = np.moveaxis(support, axis, 0).reshape(OPERATORS, -1)
        energy = np.linalg.svd(matrix, compute_uv=False)**2
        p = energy[energy > 1e-12] / energy.sum()
        result.append(float(np.exp(-np.sum(p * np.log(p)))))
    return result


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, 64)
        self.positions = nn.Embedding(8, 64)
        layer = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, STATES))
        self.register_buffer("mask", torch.ones(8, 8, dtype=torch.bool).triu(1))

    def forward(self, sequence):
        length = sequence.shape[1]
        x = self.tokens(sequence) + self.positions(torch.arange(length, device=sequence.device))
        return self.head(self.layers(x, mask=self.mask[:length, :length], is_causal=True))


@torch.inference_mode()
def evaluate(model, rows, steps, supervision):
    model.eval()
    scores = []
    for chunk in rows.split(512):
        truth = chunk[:, 6:6 + steps]
        if supervision == "final":
            prediction = model(chunk[:, :6])[:, -1].argmax(dim=-1)
            scores.append(prediction.eq(truth[:, -1])[:, None])
            continue
        teacher = model(chunk[:, :-1])[:, 5:5 + steps].argmax(dim=-1).eq(truth)
        visible = chunk[:, :6]
        for _ in range(steps):
            next_state = model(visible)[:, -1].argmax(dim=-1, keepdim=True)
            visible = torch.cat((visible, next_state), dim=1)
        correct = visible[:, 6:].eq(truth)
        scores.append(torch.cat((correct[:, -1:], correct.all(dim=1, keepdim=True), teacher), 1))
    names = ["final"]
    if supervision == "steps":
        names += ["trajectory"] + [f"teacher_step_{i + 1}" for i in range(steps)]
    return dict(zip(names, torch.cat(scores).float().mean(dim=0).tolist()))


def run(args):
    multi, atoms, block, diffuse = make_task(args.seed)
    device = torch.device("cuda")
    train_mask = support_mask(block, diffuse, args.arm, args.seed)
    assert np.all(train_mask[block & diffuse]) and not np.any(train_mask[~block & ~diffuse])
    arrays = {
        "train": np.concatenate((multi[train_mask].reshape(-1, 9), atoms)),
        "shared_unseen": multi[~block & ~diffuse].reshape(-1, 9),
        "shared_seen": multi[block & diffuse].reshape(-1, 9),
        "atoms": atoms,
    }
    rows = {name: torch.from_numpy(value).to(device) for name, value in arrays.items()}
    torch.manual_seed(args.seed)
    model = Transformer().to(device)
    adam = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    rng = torch.Generator(device=device).manual_seed(10000 + args.seed)
    train = rows["train"]
    started = time.perf_counter()
    scores = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(train), device=device, generator=rng).split(128):
            batch = train[indices]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if args.supervision == "final":
                    targets = torch.where(batch[:, 8] == PAD, batch[:, 6], batch[:, 8])
                    loss = F.cross_entropy(model(batch[:, :6])[:, -1], targets)
                else:
                    logits = model(batch[:, :-1])[:, 5:]
                    loss = F.cross_entropy(
                        logits.flatten(0, 1), batch[:, 6:].flatten(), ignore_index=int(PAD)
                    )
            adam.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
        if epoch in args.checkpoints or epoch == args.epochs:
            scores[epoch] = {
                name: evaluate(model, rows[name], 1 if name == "atoms" else 3, args.supervision)
                for name in ("shared_unseen", "shared_seen", "atoms")
            }

    result = {
        "parameters": vars(args) | {"output": str(args.output)},
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "support_effective_ranks": effective_ranks(train_mask),
        "counts": {name: len(value) for name, value in arrays.items()},
        "supervised_tokens": (
            int((arrays["train"][:, 6:] != PAD).sum()) if args.supervision == "steps" else len(train)
        ) * args.epochs,
        "scores": scores[args.epochs],
        "checkpoints": scores,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("block", "trade_10", "trade_20", "trade_30", "diffuse"),
                        required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--supervision", choices=("steps", "final"), default="steps")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
