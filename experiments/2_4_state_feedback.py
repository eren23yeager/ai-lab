"""Compare self-generated intermediate states with fixed placeholders."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stage_2_1_programs import OPS, PAD, QUERY, STATES, generate


class StateTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = 64
        self.tokens = nn.Embedding(int(PAD) + 1, hidden)
        self.positions = nn.Embedding(8, hidden)
        layer = nn.TransformerEncoderLayer(
            hidden, 4, 128, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, STATES))
        self.register_buffer("mask", torch.ones(8, 8, dtype=torch.bool).triu(1))

    def forward(self, inputs):
        positions = torch.arange(8, device=inputs.device)
        x = self.tokens(inputs) + self.positions(positions)
        x = self.layers(x, mask=self.mask, is_causal=True)
        return self.head(x[:, 5:])


def model_inputs(rows, feed_truth):
    if feed_truth:
        suffix = rows[:, 6:8].masked_fill(rows[:, 6:8] == PAD, int(QUERY))
    else:
        suffix = torch.full_like(rows[:, 6:8], int(QUERY))
    return torch.cat((rows[:, :6], suffix), dim=1)


@torch.inference_mode()
def evaluate(model, inputs, condition, final_tables):
    model.eval()
    finished, interventions = [], []
    for rows in inputs.split(512):
        visible = model_inputs(rows, False)
        has_steps = rows[:, 3] != PAD
        truth = rows[:, 6:]
        teacher = model(model_inputs(rows, condition == "feedback")).argmax(dim=-1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if condition == "feedback":
                for step in range(2):
                    predicted = model(visible)[:, step].argmax(dim=-1)
                    visible[has_steps, 6 + step] = predicted[has_steps]
            outputs = model(visible).argmax(dim=-1)
            if condition == "feedback" and final_tables is not None:
                edit = (truth[:, 1] + 1) % STATES
                visible[:, 7] = edit
                labels = final_tables[rows[:, 4] - (STATES + 2 * OPS), edit]
                interventions.append(model(visible)[:, 2].argmax(dim=-1).eq(labels))
        correct = outputs.eq(truth)
        finished.append(torch.stack((
            correct[:, 2], (correct | truth.eq(PAD)).all(dim=1), teacher[:, 2].eq(truth[:, 2])
        ), dim=1))
    scores = torch.cat(finished).float().mean(dim=0).tolist()
    result = dict(zip(("final", "whole_trace", "teacher_final"), scores))
    if interventions:
        result["edited_state_final"] = torch.cat(interventions).float().mean().item()
    return result


def choose_traces(rows, count, strategy, seed):
    rng = np.random.default_rng(47000 + seed)
    order = rng.permutation(len(rows))
    # Operator IDs already distinguish the three positions.
    transitions = (rows[:, 2:5] - STATES) * STATES + rows[:, [1, 6, 7]]
    if strategy == "uniform":
        chosen = order[:count]
    else:
        keys = transitions[order]
        covered = np.zeros(3 * OPS * STATES, dtype=bool)
        used = np.zeros(len(rows), dtype=bool)
        selected = []
        for _ in range(count):
            gains = (~covered[keys]).sum(axis=1)
            gains[used] = -1
            best = np.argmax(gains)
            selected.append(order[best])
            used[best] = True
            covered[keys[best]] = True
        chosen = np.array(selected)
    return chosen, np.unique(transitions[chosen]).size


def main(args):
    start = time.perf_counter()
    world, atoms, block, diffuse, draws = generate(args.seed, "permutation")
    support = block if args.support == "block" else diffuse
    train_programs = world[support].reshape(-1, 9).copy()
    coverage = 3 * OPS * STATES
    if args.selection != "all":
        chosen, coverage = choose_traces(train_programs, 128, args.selection, args.seed)
        active = np.ones(len(train_programs), dtype=bool)
        active[chosen] = False
        train_programs[active, 6:8] = PAD
    arrays = {
        "train": np.concatenate((train_programs, atoms)),
        "unseen": world[~block & ~diffuse].reshape(-1, 9),
        "seen": world[block & diffuse].reshape(-1, 9),
        "atoms": atoms,
    }
    device = torch.device("cuda")
    data = {name: torch.from_numpy(arr).to(device) for name, arr in arrays.items()}
    torch.manual_seed(20000 + args.seed)
    rng = torch.Generator(device=device).manual_seed(22000 + args.seed)
    model = StateTransformer().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    final_tables = torch.from_numpy(atoms[:, 8].reshape(3, OPS, STATES)[2]).to(device)
    train = data.pop("train")
    updates = 0
    checkpoints = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(train), device=device, generator=rng).split(128):
            batch = train[idx]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(model_inputs(batch, args.condition == "feedback"))
                loss = F.cross_entropy(
                    logits.flatten(0, 1), batch[:, 6:].flatten(), ignore_index=int(PAD)
                )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            updates += 1
        if epoch in (60, 120, args.epochs):
            checkpoints[epoch] = {
                name: evaluate(model, rows, args.condition, None if name == "atoms" else final_tables)
                for name, rows in data.items()
            }
    result = {
        "seed": args.seed, "family": "permutation", "support": args.support,
        "condition": args.condition, "epochs": args.epochs, "updates": updates,
        "trace_selection": args.selection, "covered_transitions": coverage,
        "annotated_traces": len(train_programs) if args.selection == "all" else 128,
        "world_draws": draws, "input_tokens": int(8 * len(train) * args.epochs),
        "supervised_labels": int((arrays["train"][:, 6:] != PAD).sum()) * args.epochs,
        "torch": torch.__version__, "numpy": np.__version__,
        "elapsed_s": round(time.perf_counter() - start, 3), "metrics": checkpoints,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.condition, args.support, args.seed, checkpoints[args.epochs], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--support", choices=("block", "diffuse"), required=True)
    parser.add_argument("--condition", choices=("feedback", "placeholder"), required=True)
    parser.add_argument("--selection", choices=("all", "uniform", "balanced"), default="all")
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
