"""Match inputs, compute and label counts while changing intermediate supervision."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stage_2_1_programs import PAD, STATES, axis_layouts, generate, witnesses


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = 64
        self.tokens = nn.Embedding(int(PAD) + 1, hidden)
        self.positions = nn.Embedding(6, hidden)
        layer = nn.TransformerEncoderLayer(
            hidden, 4, 128, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 3 * STATES))
        self.register_buffer("mask", torch.ones(6, 6, dtype=torch.bool).triu(1))

    def forward(self, inputs):
        positions = torch.arange(6, device=inputs.device)
        x = self.tokens(inputs) + self.positions(positions)
        x = self.layers(x, mask=self.mask, is_causal=True)
        return self.head(x[:, -1]).reshape(-1, 3, STATES)


@torch.inference_mode()
def statistics(model, rows):
    model.eval()
    predictions = []
    for batch in rows.split(512):
        predictions.append(model(batch[:, :6])[:, 2].argmax(-1).eq(batch[:, 8]))
    return torch.cat(predictions)


def train(args):
    start = time.perf_counter()
    world, atoms, block, diffuse, draws = generate(args.seed, args.family)
    supports = {"block": block, "diffuse": diffuse}
    if args.support.startswith("axis_"):
        supports = {f"axis_{axis}": mask for axis, mask in enumerate(axis_layouts())}
    support = supports[args.support]
    values = np.array(list(supports.values()))
    unseen = ~values.any(axis=0)
    seen = values.all(axis=0)
    train_world = world[support].copy()
    codes = np.random.default_rng(17000 + args.seed)
    outcome = train_world[..., 8]
    if args.supervision == "outcome":
        train_world[..., 6] = codes.permutation(STATES)[outcome]
        train_world[..., 7] = codes.permutation(STATES)[outcome]
    traindata = np.concatenate((train_world.reshape(-1, 9), atoms))
    arrays = {
        "unseen": world[unseen].reshape(-1, 9),
        "seen": world[seen].reshape(-1, 9),
        "atoms": atoms,
    }
    device = torch.device("cuda")
    eval_rows = {name: torch.from_numpy(value).to(device) for name, value in arrays.items()}
    rows = torch.from_numpy(traindata).to(device)
    torch.manual_seed(20000 + args.seed)
    rng = torch.Generator(device=device).manual_seed(22000 + args.seed)
    model = Transformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    checkpoints = {}
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(rows), device=device, generator=rng).split(128):
            batch = rows[indices]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(batch[:, :6])
                loss = F.cross_entropy(
                    logits.flatten(0, 1), batch[:, 6:].flatten(), ignore_index=int(PAD)
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
        if epoch in (60, 120, args.epochs):
            correct = {k: statistics(model, v) for k, v in eval_rows.items()}
            checkpoints[epoch] = {k: v.float().mean().item() for k, v in correct.items()}
    result = {
        "seed": args.seed, "family": args.family, "support": args.support,
        "supervision": args.supervision, "epochs": args.epochs, "updates": updates,
        "world_draws": draws, "input_tokens": int(6 * rows.shape[0] * args.epochs),
        "supervised_labels": int((traindata[:, 6:] != PAD).sum()) * args.epochs,
        "eval_counts": {k: len(v) for k, v in eval_rows.items()},
        "train_programs": int(support.sum()), "torch": torch.__version__,
        "numpy": np.__version__, "device": torch.cuda.get_device_name(),
        "elapsed_s": round(time.perf_counter() - start, 3),
        "metrics": checkpoints,
        "unseen_program_ids": np.flatnonzero(unseen).tolist(),
        "unseen_program_witnesses": witnesses(support)[unseen].tolist(),
        "unseen_program_correct": correct["unseen"].reshape(-1, STATES).sum(dim=1).tolist(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.family, args.supervision, args.support, args.seed, checkpoints[args.epochs],
          result["elapsed_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--family", choices=("permutation", "affine"), required=True)
    parser.add_argument("--support", choices=("block", "diffuse", "axis_0", "axis_1", "axis_2"),
                        required=True)
    parser.add_argument("--supervision", choices=("outcome", "process"), required=True)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
