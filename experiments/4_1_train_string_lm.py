"""Run matched autoregressive fine-tuning on public string operators."""
import argparse
import json
import string
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from stage_4_1_string_programs import BANKS, WIDTH, make_data, rotate


MODEL = "/mnt/data/models/gemma-3-1b-it"
CHARS = string.ascii_letters + string.digits + "~"
PAD_CHAR = CHARS.index("~")
ANSWER_LEN = 3 * WIDTH


def chars(text):
    return [CHARS.index(c) for c in text.ljust(WIDTH, "~")]


def format_rows(rows, tokenizer):
    prompts, states, auxiliary, valid = [], [], [], []
    for value, names, outputs in rows:
        fields = [f"Input: {value}\nOperations:", f" {names[0]}"]
        fields.extend(f"; {op}" for op in names[1:])
        fields.append("\nStates:")
        tokens = [token for field in fields
                  for token in tokenizer.encode(field, add_special_tokens=False)]
        prompts.append([tokenizer.bos_token_id, *tokens])
        blocks = [chars(text) for text in outputs]
        length = len(blocks)
        blocks.extend([[PAD_CHAR] * WIDTH for _ in range(3 - length)])
        true = [c for block in blocks for c in block]
        aux = (chars(value[::-1]) + chars(rotate(value, 2)) + true[-WIDTH:]
               if length == 3 else true)
        states.append(true)
        auxiliary.append(aux)
        valid.append([True] * (length * WIDTH) + [False] * ((3 - length) * WIDTH))
    return prompts, states, auxiliary, valid


def as_tensor(formatted, pad, width, device):
    prompts, states, auxiliary, valid = formatted
    inputs = torch.full((len(prompts), width), pad, dtype=torch.long)
    for row, prompt in zip(inputs, prompts):
        row[-len(prompt):] = torch.tensor(prompt)
    return {
        "inputs": inputs.to(device), "states": torch.tensor(states, device=device),
        "auxiliary": torch.tensor(auxiliary, device=device),
        "valid": torch.tensor(valid, device=device),
    }


def positions(mask):
    return (mask.long().cumsum(dim=-1) - 1).clamp_min(0)


def train_scores(model, tokens, inputs, labels, pad):
    seq = torch.cat((inputs, tokens[labels[:, :-1]]), dim=-1)
    mask = seq.ne(pad)
    output = model.model(input_ids=seq, attention_mask=mask, position_ids=positions(mask),
                         use_cache=False)
    hidden = output.last_hidden_state[:, -ANSWER_LEN:]
    return F.linear(hidden, model.get_output_embeddings().weight[tokens])


@torch.inference_mode()
def predict(model, tokens, inputs, pad, steps=ANSWER_LEN):
    current = inputs
    mask = current.ne(pad)
    index = positions(mask)
    cached = None
    predictions = []
    w = model.get_output_embeddings().weight[tokens]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for step in range(steps):
            out = model.model(input_ids=current, attention_mask=mask, position_ids=index,
                              past_key_values=cached, use_cache=True)
            cached = out.past_key_values
            pred = F.linear(out.last_hidden_state[:, -1], w).argmax(dim=-1)
            predictions.append(pred)
            if step + 1 < steps:
                current = tokens[pred, None]
                index = mask.sum(dim=-1, keepdim=True)
                mask = F.pad(mask, (0, 1), value=True)
    return torch.stack(predictions, dim=1)


@torch.inference_mode()
def evaluate(model, tokens, data, pad):
    model.eval()
    predictions = torch.cat([predict(model, tokens, inputs, pad)
                             for inputs in data["inputs"].split(128)])
    true = predictions.eq(data["states"]).reshape(-1, 3, WIDTH).all(dim=2)
    aux = predictions.eq(data["auxiliary"]).reshape(-1, 3, WIDTH).all(dim=2)
    valid = data["valid"][:, ::WIDTH]
    return {
        "state_accuracy": (true.logical_and(valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1)).tolist(),
        "auxiliary_accuracy": (aux.logical_and(valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1)).tolist(),
        "trace_accuracy": (true | ~valid).all(dim=1).float().mean().item(),
        "correct_final": true[:, -1].tolist(),
    }


@torch.inference_mode()
def swap_second_state(model, tokens, data, rows, pad):
    rng = np.random.default_rng(47602)
    last_ops = dict(BANKS[-1])
    selected = rng.choice(len(rows), 160, replace=False)
    donor_indexes, counterfactual = [], []
    for i in selected:
        _, names, states = rows[i]
        apply = last_ops[names[-1]]
        candidates = []
        for j, (_, donor_names, donor_states) in enumerate(rows):
            if all(a != b for a, b in zip(names, donor_names, strict=True)):
                edited = apply(donor_states[1])
                if edited != states[-1] and edited != donor_states[-1]:
                    candidates.append((j, edited))
        j, edited = candidates[rng.integers(len(candidates))]
        donor_indexes.append(j)
        counterfactual.append(chars(edited))

    columns = data["inputs"][selected]
    donor_predictions = torch.cat([
        predict(model, tokens, prompts, pad)
        for prompts in data["inputs"][donor_indexes].split(64)
    ])
    true = data["states"][selected]
    donor = data["states"][donor_indexes]
    donor_second = donor_predictions[:, WIDTH:2 * WIDTH]
    first_state = true[:, :WIDTH]
    expected = torch.tensor(counterfactual, device=data["inputs"].device)

    def continue_with(second):
        conditioned = torch.cat((columns, tokens[first_state], tokens[second]), dim=1)
        return torch.cat([predict(model, tokens, prompts, pad, steps=WIDTH)
                          for prompts in conditioned.split(64)])

    natural = continue_with(true[:, WIDTH:2 * WIDTH])
    transfer = continue_with(donor_second)
    eligible = donor_second.eq(donor[:, WIDTH:2 * WIDTH]).all(dim=1)
    follow = transfer.eq(expected).all(dim=1)
    return {
        "rows": len(selected),
        "ordinary_final_given_gold_prefix": natural.eq(true[:, -WIDTH:]).all(dim=1).float().mean().item(),
        "correct_second_donors": int(eligible.sum()),
        "follow_all": follow.float().mean().item(),
        "follow_when_donor_correct": follow[eligible].float().mean().item() if eligible.any() else None,
        "keep_recipient_when_donor_correct": (
            transfer[eligible].eq(true[eligible, -WIDTH:]).all(dim=1).float().mean().item()
            if eligible.any() else None
        ),
    }


def train(args):
    start = time.perf_counter()
    data, tests, metadata = make_data(args.seed, args.orbits)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    all_data = {name: format_rows(rows, tok) for name, rows in (data | tests).items()}
    length = max(len(prompt) for rows in all_data.values() for prompt in rows[0])
    token_ids = [tok.encode(c, add_special_tokens=False) for c in CHARS]
    assert all(len(ids) == 1 for ids in token_ids)
    assert len({ids[0] for ids in token_ids}) == len(token_ids)
    active_prompt_tokens = sum(map(len, all_data["block"][0]))
    assert active_prompt_tokens == sum(map(len, all_data["diffuse"][0]))
    device = torch.device("cuda")
    examples = {name: as_tensor(rows, tok.pad_token_id, length, device)
                for name, rows in all_data.items() if name in tests or name == args.support}
    tokens = torch.tensor([t[0] for t in token_ids], device=device)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    model.get_input_embeddings().requires_grad_(False)
    model.get_output_embeddings().requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5, fused=True)
    shuffle = torch.Generator(device=device).manual_seed(43600 + args.seed)
    rows = examples.pop(args.support)
    targets = rows["states" if args.supervision == "process" else "auxiliary"]
    supervised = int(rows["valid"].sum().item())
    checkpoints = {}
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(targets), device=device, generator=shuffle).split(32):
            target = targets[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = train_scores(model, tokens, rows["inputs"][idx], target, tok.pad_token_id)
                loss = F.cross_entropy(z.flatten(0, 1),
                                       target.masked_fill(~rows["valid"][idx], -100).flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
            if args.smoke and updates == 2:
                checkpoints[epoch] = {k: evaluate(model, tokens, {i: v[:8] for i, v in d.items()},
                                                   tok.pad_token_id) for k, d in examples.items()}
                break
        if args.smoke:
            break
        if epoch in (1, args.epochs):
            checkpoints[epoch] = {name: evaluate(model, tokens, d, tok.pad_token_id)
                                  for name, d in examples.items()}
            print(epoch, args.seed, args.support, args.supervision,
                  {k: v["state_accuracy"] for k, v in checkpoints[epoch].items()},
                  round(time.perf_counter() - start, 1), flush=True)
    result = {
        "dataset": metadata, "model": MODEL, "support": args.support,
        "supervision": args.supervision, "epochs": args.epochs, "updates": updates,
        "batch_size": 32, "prompt_tokens_padded": length, "active_prompt_tokens_per_epoch": active_prompt_tokens,
        "generated_tokens": ANSWER_LEN,
        "training_examples": len(targets), "labels_per_epoch": supervised,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "torch": torch.__version__, "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_s": round(time.perf_counter() - start, 3), "metrics": checkpoints,
    }
    if not args.smoke and args.seed in (402, 404) and args.supervision == "process":
        split = "unseen" if args.seed == 402 else "unseen_new_input"
        result["second_state_intervention"] = swap_second_state(
            model, tokens, examples[split], tests[split], tok.pad_token_id
        )
        result["second_state_intervention"]["split"] = split
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("done", args.seed, args.support, args.supervision, result["elapsed_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--support", choices=("block", "diffuse"), required=True)
    parser.add_argument("--supervision", choices=("process", "input_aux"), required=True)
    parser.add_argument("--orbits", type=int, choices=(4, 12), default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
