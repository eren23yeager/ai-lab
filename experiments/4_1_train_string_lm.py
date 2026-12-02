"""Run matched autoregressive fine-tuning on public sequence operators."""
import argparse
import json
import string
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from stage_4_1_string_programs import BANKS, WIDTH, make_data, rotate
from stage_5_1_coupled_strings import make_coupled_data
from stage_6_1_list_programs import make_list_data
from stage_9_2_terminal_intervention import CONDITIONS, SPLIT, fingerprint, pair_plan


MODEL = "/mnt/data/models/gemma-3-1b-it"
CHARS = string.ascii_letters + string.digits + "~"
PAD_CHAR = CHARS.index("~")
ANSWER_LEN = 3 * WIDTH


def chars(text):
    return [CHARS.index(c) for c in text.ljust(WIDTH, "~")]


def format_rows(rows, tokenizer, character_inputs=False):
    @lru_cache(maxsize=None)
    def encode_field(field):
        return tokenizer.encode(field, add_special_tokens=False)

    prompts, states, auxiliary, final_only, valid = [], [], [], [], []
    for value, names, outputs in rows:
        fields = (["Input: ", *value, "\nOperations:"] if character_inputs
                  else [f"Input: {value}\nOperations:"])
        fields.append(f" {names[0]}")
        fields.extend(f"; {op}" for op in names[1:])
        fields.append("\nStates:")
        tokens = [token for field in fields for token in encode_field(field)]
        if tokenizer.bos_token_id is not None:
            tokens.insert(0, tokenizer.bos_token_id)
        prompts.append(tokens)
        blocks = [chars(text) for text in outputs]
        length = len(blocks)
        blocks.extend([[PAD_CHAR] * WIDTH for _ in range(3 - length)])
        true = [c for block in blocks for c in block]
        aux = (chars(value[::-1]) + chars(rotate(value, 2)) + true[-WIDTH:]
               if length == 3 else true)
        states.append(true)
        auxiliary.append(aux)
        final_only.append([PAD_CHAR] * (2 * WIDTH) + true[-WIDTH:] if length == 3 else true)
        valid.append([True] * (length * WIDTH) + [False] * ((3 - length) * WIDTH))
    return prompts, states, auxiliary, final_only, valid


def as_tensor(formatted, pad, width, device):
    prompts, states, auxiliary, final_only, valid = formatted
    inputs = torch.full((len(prompts), width), pad, dtype=torch.long)
    for row, prompt in zip(inputs, prompts):
        row[-len(prompt):] = torch.tensor(prompt)
    return {
        "inputs": inputs.to(device),
        "states": torch.from_numpy(np.asarray(states, dtype=np.int64)).to(device),
        "auxiliary": torch.from_numpy(np.asarray(auxiliary, dtype=np.int64)).to(device),
        "final_only": torch.from_numpy(np.asarray(final_only, dtype=np.int64)).to(device),
        "valid": torch.from_numpy(np.asarray(valid, dtype=np.bool_)).to(device),
    }


def positions(mask):
    return (mask.long().cumsum(dim=-1) - 1).clamp_min(0)


def train_scores(model, tokens, inputs, labels, pad):
    seq = torch.cat((inputs, tokens[labels[:, :-1]]), dim=-1)
    mask = seq.ne(pad)
    output = model.model(input_ids=seq, attention_mask=mask, position_ids=positions(mask),
                         use_cache=False)
    hidden = output.last_hidden_state[:, -labels.shape[1]:]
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
def evaluate(model, tokens, data, pad, fixed_prefix=False):
    model.eval()
    inputs = data["inputs"]
    if fixed_prefix and data["valid"][:, -1].all():
        prefix = inputs.new_full((len(inputs), 2 * WIDTH), PAD_CHAR)
        inputs = torch.cat((inputs, tokens[prefix]), dim=1)
        final = torch.cat([predict(model, tokens, batch, pad, steps=WIDTH)
                           for batch in inputs.split(128)])
        predictions = torch.cat((prefix, final), dim=1)
    else:
        predictions = torch.cat([predict(model, tokens, batch, pad) for batch in inputs.split(128)])
    true = predictions.eq(data["states"]).reshape(-1, 3, WIDTH).all(dim=2)
    aux = predictions.eq(data["auxiliary"]).reshape(-1, 3, WIDTH).all(dim=2)
    valid = data["valid"][:, ::WIDTH]
    filler = predictions[:, :2 * WIDTH].eq(PAD_CHAR).reshape(-1, 2, WIDTH).all(dim=2)
    return {
        "state_accuracy": (true.logical_and(valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1)).tolist(),
        "auxiliary_accuracy": (aux.logical_and(valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1)).tolist(),
        "trace_accuracy": (true | ~valid).all(dim=1).float().mean().item(),
        "both_filler_blocks": filler.all(dim=1).float().mean().item(),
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


@torch.inference_mode()
def repair_states(model, tokens, data, pad, ordinary_final):
    inputs = data["inputs"]
    one, two, final = data["states"].split(WIDTH, dim=1)

    def decode(prefix, steps):
        prompts = torch.cat((inputs, tokens[prefix]), dim=1)
        return torch.cat([predict(model, tokens, batch, pad, steps=steps)
                          for batch in prompts.split(128)])

    native_one, native_two = decode(one[:, :0], 2 * WIDTH).split(WIDTH, dim=1)
    revised_two = decode(one, WIDTH)
    prefixes = {
        "native": (native_one, native_two), "first": (one, revised_two),
        "second": (native_one, two), "both": (one, two),
    }
    correct_final = {name: decode(torch.cat(blocks, dim=1), WIDTH).eq(final).all(dim=1).tolist()
                     for name, blocks in prefixes.items()}
    return {
        "final": correct_final,
        "native_first": native_one.eq(one).all(dim=1).tolist(),
        "native_second": native_two.eq(two).all(dim=1).tolist(),
        "second_after_first_repair": revised_two.eq(two).all(dim=1).tolist(),
        "native_final_correctness_disagreements": sum(a != b for a, b in
                                                      zip(correct_final["native"], ordinary_final, strict=True)),
    }


@torch.inference_mode()
def evaluate_terminal_intervention(model, tokens, data, pad, plan):
    indexes = [[pair[key] for pair in plan["pairs"]] for key in ("recipient_index", "donor_index")]
    predictions = {}
    for name, (context, first, second) in CONDITIONS.items():
        prompts = torch.cat((data["inputs"][indexes[context]],
                             tokens[data["states"][indexes[first], :WIDTH]],
                             tokens[data["states"][indexes[second], WIDTH:2 * WIDTH]]), dim=1)
        output = torch.cat([predict(model, tokens, batch, pad, steps=WIDTH)
                            for batch in prompts.split(128)])
        predictions[name] = ["".join(CHARS[token] for token in row) for row in output.tolist()]
    return {**plan, "predictions": predictions, "tokens_per_prediction": WIDTH,
            "evaluation_rows": len(plan["pairs"]) * len(CONDITIONS)}


def train(args):
    start = time.perf_counter()
    if args.list_domain:
        dataset = lambda seed, width: make_list_data(seed, width, args.list_program_offset)
    else:
        dataset = make_coupled_data if args.coupled else make_data
    data, tests, metadata = dataset(args.seed, args.orbits)
    if args.terminal_mechanism:
        other = 12 if args.orbits == 6 else 6
        other_data, other_tests, _ = dataset(args.seed, other)
        assert tests == other_tests
        plan = pair_plan(tests[SPLIT], data[args.support], other_data[args.support], args.seed, args.list_domain)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    all_data = {name: format_rows(rows, tok, character_inputs=args.coupled or args.list_domain)
                for name, rows in (data | tests).items()}
    length = max(len(prompt) for rows in all_data.values() for prompt in rows[0])
    token_ids = [tok.encode(c, add_special_tokens=False) for c in CHARS]
    assert all(len(ids) == 1 for ids in token_ids)
    assert len({ids[0] for ids in token_ids}) == len(token_ids)
    active_prompt_tokens = sum(map(len, all_data[args.support][0]))
    if "block" in all_data:
        assert sum(map(len, all_data["block"][0])) == sum(map(len, all_data["diffuse"][0]))
    device = torch.device("cuda")
    examples = {name: as_tensor(rows, tok.pad_token_id, length, device)
                for name, rows in all_data.items() if name in tests or name == args.support}
    tokens = torch.tensor([t[0] for t in token_ids], device=device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    model.get_input_embeddings().requires_grad_(False)
    model.get_output_embeddings().requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5, fused=True)
    order_seed = args.order_seed if args.order_seed is not None else 43600 + args.seed
    shuffle = torch.Generator(device=device).manual_seed(order_seed)
    rows = examples.pop(args.support)
    target_field = {"process": "states", "input_aux": "auxiliary", "final_only": "final_only",
                    "answer_loss": "final_only"}
    targets = rows[target_field[args.supervision]]
    fixed_prefix = args.supervision == "answer_loss"
    valid = rows["valid"]
    if fixed_prefix:
        valid = valid.clone()
        valid[valid[:, -1], :2 * WIDTH] = False
    supervised = int(valid.sum().item())
    checkpoints = {}
    checkpoint_updates = {}
    repairs = {}
    interventions = {}
    evaluation_epochs = {1, args.epochs, *args.checkpoints}
    updates = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(targets), device=device, generator=shuffle).split(32):
            target = targets[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = train_scores(model, tokens, rows["inputs"][idx], target, tok.pad_token_id)
                loss = F.cross_entropy(z.flatten(0, 1),
                                       target.masked_fill(~valid[idx], -100).flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
            if args.smoke and updates == 2:
                checkpoints[epoch] = {k: evaluate(model, tokens, {i: v[:8] for i, v in d.items()},
                                                   tok.pad_token_id, fixed_prefix) for k, d in examples.items()}
                break
        if args.smoke:
            break
        if epoch in evaluation_epochs:
            checkpoint_updates[epoch] = updates
            checkpoints[epoch] = {name: evaluate(model, tokens, d, tok.pad_token_id, fixed_prefix)
                                  for name, d in examples.items()}
            if (args.list_domain or args.terminal_mechanism) and args.supervision == "process":
                split = "unseen_new_input"
                repairs[epoch] = repair_states(model, tokens, examples[split], tok.pad_token_id,
                                               checkpoints[epoch][split]["correct_final"])
            if args.terminal_mechanism and epoch in args.checkpoints:
                interventions[epoch] = evaluate_terminal_intervention(
                    model, tokens, examples[SPLIT], tok.pad_token_id, plan
                )
            print(epoch, args.seed, args.support, args.supervision,
                  {k: v["state_accuracy"] for k, v in checkpoints[epoch].items()},
                  round(time.perf_counter() - start, 1), flush=True)
    result = {
        "dataset": metadata, "model": args.model, "support": args.support,
        "supervision": args.supervision, "epochs": args.epochs, "updates": updates,
        "batch_size": 32, "prompt_tokens_padded": length, "active_prompt_tokens_per_epoch": active_prompt_tokens,
        "generated_tokens": ANSWER_LEN,
        "fixed_prefix_tokens": 2 * WIDTH if fixed_prefix else 0,
        "training_examples": len(targets), "labels_per_epoch": supervised,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "torch": torch.__version__, "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
        "list_program_offset": args.list_program_offset,
        "elapsed_s": round(time.perf_counter() - start, 3), "metrics": checkpoints,
    }
    if repairs:
        result["state_repairs"] = repairs
    if args.checkpoints:
        result["checkpoint_updates"] = checkpoint_updates
    if interventions:
        result["earlier_terminal_interventions"] = interventions
    if args.terminal_mechanism:
        result["terminal_intervention"] = evaluate_terminal_intervention(
            model, tokens, examples[SPLIT], tok.pad_token_id, plan
        )
        result["ordered_training_rows_sha256"] = fingerprint(data[args.support])
        result["ordered_test_rows_sha256"] = {name: fingerprint(rows) for name, rows in tests.items()}
        result["order_seed"] = order_seed
    if not args.terminal_mechanism and not args.smoke and not args.list_domain and args.supervision == "process" and (
            args.coupled or args.seed in (402, 404)):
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
    parser.add_argument("--supervision", choices=("process", "input_aux", "final_only", "answer_loss"),
                        required=True)
    parser.add_argument("--orbits", type=int, choices=(4, 6, 12))
    parser.add_argument("--model", default=MODEL)
    datasets = parser.add_mutually_exclusive_group()
    datasets.add_argument("--coupled", action="store_true")
    datasets.add_argument("--list-domain", action="store_true")
    parser.add_argument("--list-program-offset", choices=(0, 3), type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[])
    parser.add_argument("--order-seed", type=int)
    parser.add_argument("--terminal-mechanism", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    widths = (6, 12) if args.coupled or args.list_domain else (4, 12)
    if args.orbits is None:
        args.orbits = widths[0]
    if args.orbits not in widths:
        parser.error(f"--orbits must be {widths[0]} or {widths[1]} for the selected dataset")
    if args.list_domain and args.support != "diffuse":
        parser.error("--list-domain requires --support diffuse")
    if args.list_program_offset and not args.list_domain:
        parser.error("--list-program-offset requires --list-domain")
    if args.checkpoints and (args.smoke or any(not 1 < epoch < args.epochs for epoch in args.checkpoints)):
        parser.error("--checkpoints requires full training and epochs between the first and final epochs")
    if args.terminal_mechanism and not ((args.list_domain or args.coupled) and
                                        args.supervision == "process" and not args.smoke):
        parser.error("--terminal-mechanism requires a full list or coupled process run")
    train(args)
