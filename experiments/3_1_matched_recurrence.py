"""Compare fixed slots, continuous carry and symbolic carry at equal forward budgets."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stage_3_1_bitvector_programs import OPS, PAD, QUERY, STATE_COUNT, WIDTHS, generate


class Model(nn.Module):
    def __init__(self, carry):
        super().__init__()
        self.carry = carry
        size = 64
        self.tokens = nn.Embedding(int(PAD) + 1, size)
        self.positions = nn.Embedding(8, size)
        block = nn.TransformerEncoderLayer(
            size, 4, 128, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(size)
        self.head = nn.Linear(size, 1 << WIDTHS[1])
        self.register_buffer("causal", torch.ones(8, 8, dtype=torch.bool).triu(1))

    def forward(self, programs, transplanted=None):
        slots = programs[:, :1].new_full((len(programs), 2), int(QUERY))
        base = self.tokens(torch.cat((programs, slots), dim=1))
        positions = self.positions.weight
        has_three_steps = programs[:, 2:5].ne(int(PAD)).all(dim=1, keepdim=True)
        current = base
        outputs = []
        for step, width in enumerate(WIDTHS[1:]):
            hidden = self.norm(self.encoder(
                current + positions, mask=self.causal, is_causal=True
            )[:, step + 5])
            logits = self.head(hidden)[:, :1 << width]
            outputs.append(logits)
            if step == 2:
                break
            probability = logits.float().softmax(dim=-1)
            hard = F.one_hot(probability.argmax(dim=-1), 1 << width)
            weights = hard + (probability - probability.detach())
            discrete = F.linear(weights, self.tokens.weight[:1 << width].T)
            slot = step + 6
            if self.carry == "grounded":
                feedback = discrete
            elif self.carry == "latent":
                feedback = hidden
            else:
                feedback = base[:, slot]
            if step == 1 and transplanted is not None:
                feedback = transplanted
            feedback = torch.where(has_three_steps, feedback, base[:, slot])
            current = torch.cat((current[:, :slot], feedback[:, None], current[:, slot + 1:]), dim=1)
        return outputs, feedback


def intervention_data(rows, tables):
    rng = np.random.default_rng(27403)
    last = rows[:, 4] - (STATE_COUNT + 2 * OPS)
    donated_states, final_truth = rows[:, 7], rows[:, 8]
    indexes, answers = [], []
    for i in range(len(rows)):
        edited = tables[last[i], donated_states]
        valid = ((rows[i, 2:5] != rows[:, 2:5]).all(axis=1)
                 & (edited != final_truth[i]) & (edited != final_truth))
        j = rng.choice(np.flatnonzero(valid))
        indexes.append(j)
        answers.append(edited[j])
    return rows[indexes], np.array(answers)


@torch.inference_mode()
def evaluate(model, data, transplant=None):
    model.eval()
    correct, transferred, donor_correct = [], [], []
    for offset in range(0, len(data), 512):
        rows = data[offset:offset + 512]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(rows[:, :6])
            predictions = torch.stack([step.argmax(dim=-1) for step in logits], dim=1)
            if transplant is not None:
                donor, expected = [a[offset:offset + 512] for a in transplant]
                donor_logits, donated = model(donor[:, :6])
                to_check, _ = model(rows[:, :6], transplanted=donated)
                transferred.append(to_check[-1].argmax(dim=-1).eq(expected))
                donor_correct.append(donor_logits[1].argmax(dim=-1).eq(donor[:, 7]))
        truth = rows[:, 6:]
        correct.append(predictions.eq(truth).float().masked_fill(truth.eq(int(PAD)), torch.nan))
    labels = torch.cat(correct)
    result = {
        "step_acc": labels.nanmean(dim=0).tolist(),
        "trace_acc": labels.nan_to_num(1).prod(dim=1).mean().item(),
    }
    if transferred:
        selected = torch.cat(donor_correct)
        success = torch.cat(transferred)
        result["transplant_acc"] = success.float().mean().item()
        result["donor_step_acc"] = selected.float().mean().item()
    return result


@torch.inference_mode()
def suffix_forks(model, test, tables):
    rng = np.random.default_rng(34820)
    signatures = tables.T
    assert np.unique(signatures, axis=0).shape[0] == len(signatures)
    assert all(np.unique(signature).size >= 2 for signature in signatures)
    donor = test[rng.choice(len(test), 512, replace=False)]
    recipient = []
    for row in donor:
        eligible = ((test[:, 1:4] != row[1:4]).all(axis=1) & (test[:, 7] != row[7]))
        recipient.append(test[rng.choice(np.flatnonzero(eligible)), :6])
    recipient = np.repeat(np.array(recipient), OPS, axis=0)
    recipient[:, 4] = STATE_COUNT + 2 * OPS + np.tile(np.arange(OPS), len(donor))
    device = model.tokens.weight.device
    donor_rows = torch.from_numpy(donor[:, :6]).to(device)
    recipients = torch.from_numpy(recipient).to(device)
    expected = torch.from_numpy(signatures[donor[:, 7]]).to(device)

    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, carried = model(donor_rows)
        carried = carried.repeat_interleave(OPS, dim=0)
        output = []
        for inputs, state in zip(recipients.split(512), carried.split(512), strict=True):
            logits, _ = model(inputs, transplanted=state)
            output.append(logits[-1].argmax(dim=-1))
    result = torch.cat(output).reshape(len(donor), OPS).eq(expected)
    return {
        "donors": len(donor), "suffixes": OPS,
        "per_suffix_acc": result.float().mean().item(),
        "all_suffixes_acc": result.all(dim=1).float().mean().item(),
    }


def replace_auxiliary_targets(programs, seed):
    rng = np.random.default_rng(49000 + seed)
    alternative = programs.copy()
    for step, width in enumerate(WIDTHS[1:3]):
        code = rng.permutation(1 << width)
        alternative[:, 6 + step] = code[alternative[:, 1] >> (WIDTHS[0] - width)]
    return alternative


def train(args):
    start = time.perf_counter()
    rows, atoms, supports, tables, opcodes, attempts = generate(args.seed)
    support = supports[args.support]
    common_unseen = ~supports["block"] & ~supports["diffuse"]
    test = rows[common_unseen].reshape(-1, 9)
    seen = rows[supports["block"] & supports["diffuse"]].reshape(-1, 9)
    train_programs = rows[support].reshape(-1, 9)
    aux_seen = None
    if args.supervision == "input_aux":
        train_programs = replace_auxiliary_targets(train_programs, args.seed)
        aux_seen = replace_auxiliary_targets(seen, args.seed)
    elif args.supervision == "outcome":
        train_programs = train_programs.copy()
        train_programs[:, 6:8] = int(PAD)
    training = np.concatenate((train_programs, atoms))
    device = torch.device("cuda")
    train_rows, test_rows, seen_rows, atom_rows = (
        torch.from_numpy(a).to(device) for a in (training, test, seen, atoms)
    )
    if aux_seen is not None:
        aux_seen = torch.from_numpy(aux_seen).to(device)
    transplant = None
    if args.carry != "static":
        transplant = tuple(torch.from_numpy(a).to(device) for a in intervention_data(test, tables))
    torch.manual_seed(36000 + args.seed)
    shuffle = torch.Generator(device=device).manual_seed(37000 + args.seed)
    model = Model(args.carry).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
    steps = 0
    checkpoints = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(train_rows), device=device, generator=shuffle).split(256):
            batch = train_rows[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(batch[:, :6])
                loss = sum(F.cross_entropy(logit, batch[:, 6 + i], ignore_index=int(PAD), reduction="sum")
                           for i, logit in enumerate(logits))
                loss = loss / batch[:, 6:].ne(int(PAD)).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
        if epoch in (40, 80, args.epochs):
            checkpoints[epoch] = {
                "unseen": evaluate(model, test_rows, transplant if epoch == args.epochs else None),
                "seen": evaluate(model, seen_rows),
                "atoms": evaluate(model, atom_rows),
            }
            if aux_seen is not None:
                checkpoints[epoch]["seen_supervised"] = evaluate(model, aux_seen)

    result = {
        "seed": args.seed, "carry": args.carry, "support": args.support,
        "supervision": args.supervision,
        "training_rows": len(training), "test_rows": len(test), "epochs": args.epochs,
        "optimizer_updates": steps, "transformer_forwards_per_batch": 3, "sequence_length": 8,
        "labels": int((training[:, 6:] != PAD).sum()) * args.epochs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "world_draws": attempts, "opcodes": opcodes, "torch": torch.__version__,
        "cuda": torch.version.cuda, "numpy": np.__version__,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_s": round(time.perf_counter() - start, 3), "metrics": checkpoints,
    }
    if args.forks:
        result["suffix_forks"] = suffix_forks(model, test, tables)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.seed, args.support, args.carry, result["elapsed_s"],
          checkpoints[args.epochs]["unseen"], checkpoints[args.epochs]["seen"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--carry", choices=("static", "latent", "grounded"), required=True)
    parser.add_argument("--support", choices=("block", "diffuse"), required=True)
    parser.add_argument("--supervision", choices=("process", "input_aux", "outcome"),
                        default="process")
    parser.add_argument("--forks", action="store_true")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
