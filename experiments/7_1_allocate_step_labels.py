"""Freeze repair-guided allocation and run equal-budget label placement."""
import argparse
import hashlib
import json
import time
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from stage_6_1_list_programs import BANKS, encode, inputs_by_support, make_list_data


trainer = import_module("4_1_train_string_lm")
ROOT = Path("runs/step_labels")
MODEL = ".cache/qwen3_06b"
ARMS = ("guided", "first", "second", "random")
DEV = (601, 602)
HOLDOUT = (714, 719)
PRIMARY = "unseen_new_input"
WIDTH = trainer.WIDTH
BATCH = 32
EPOCHS = 4


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def freeze_policy(path):
    middle = {name: np.zeros(3, dtype=int) for name, *_ in BANKS[1]}
    sources = {}
    for seed in DEV:
        _, tests, metadata = make_list_data(seed, 6)
        rows = tests[PRIMARY]
        source = Path(f"runs/list_domain/qwen_process_6_{seed}.json").read_bytes()
        result = json.loads(source)
        assert result["dataset"] == metadata
        repairs = result["state_repairs"]["1"]["final"]
        for (_, ops, _), native, first, second in zip(
            rows, repairs["native"], repairs["first"], repairs["second"], strict=True
        ):
            middle[ops[1]] += [1, int(first) - int(native), int(second) - int(native)]
        sources[str(seed)] = {
            "result_sha256": hashlib.sha256(source).hexdigest(),
            "ordered_dev_rows_sha256": fingerprint(rows),
        }

    strata = {}
    for op, (rows, net_first, net_second) in middle.items():
        first, second = max(0, int(net_first)), max(0, int(net_second))
        probability = first / (first + second) if first + second else 0.5
        strata[op] = {"rows": int(rows), "net_first": int(net_first),
                      "net_second": int(net_second), "first_fraction": probability}
    with path.open("x") as file:
        json.dump({"sources": sources, "checkpoint": 1, "orbits": 6, "strata": strata},
                  file, indent=2)
        file.write("\n")


def allocate(rows, policy, seed, random_seed=None):
    groups = {}
    for x, ops, states in rows:
        if len(states) == 3:
            groups.setdefault(ops[1], {})[x, ops] = None
    rng = np.random.default_rng(48700 + seed)
    guided = {}
    for op, group in groups.items():
        count = round(len(group) * policy["strata"][op]["first_fraction"])
        first = set(rng.choice(len(group), count, replace=False))
        guided.update({key: 1 if i in first else 2 for i, key in enumerate(group)})
    permutation_rng = rng if random_seed is None else np.random.default_rng(random_seed)
    random = dict(zip(guided, permutation_rng.permutation(list(guided.values())).tolist(), strict=True))
    assert Counter(guided.values()) == Counter(random.values())
    return {
        "guided": guided, "random": random,
        "first": dict.fromkeys(guided, 1), "second": dict.fromkeys(guided, 2),
    }


def split_data(seed):
    data, tests, metadata = make_list_data(seed, 6)
    heldout = set(metadata["heldout_inputs"])
    dev_inputs = {encode(x) for dev_seed in DEV for group in inputs_by_support(dev_seed) for x in group}
    other = next(other for other in HOLDOUT if other != seed)
    other_heldout = set(map(encode, inputs_by_support(other)[2]))
    assert not heldout & (dev_inputs | other_heldout)
    return data["diffuse"], tests, metadata


@torch.inference_mode()
def evaluate(model, tokens, data, selectors, pad):
    model.eval()
    query = torch.where(data["valid"][:, -1], selectors[2], selectors[0])
    prompts = torch.cat((data["inputs"], query[:, None]), dim=1)
    outputs = torch.cat([trainer.predict(model, tokens, batch, pad, steps=WIDTH)
                         for batch in prompts.split(128)])
    target = torch.where(data["valid"][:, -1, None],
                         data["states"][:, -WIDTH:], data["states"][:, :WIDTH])
    correct = outputs.eq(target).all(dim=1)
    return {"accuracy": correct.float().mean().item(), "correct_final": correct.tolist()}


def run(args):
    start = time.perf_counter()
    policy_bytes = args.policy.read_bytes()
    rows, tests, metadata = split_data(args.seed)
    allocation = allocate(rows, json.loads(policy_bytes), args.seed, args.random_seed)[args.arm]
    assert len(allocation) == 7776
    stages = [allocation.get((x, ops), 0) for x, ops, _ in rows]
    exposures = Counter(stages)
    assert exposures[0] == 1728 and len(rows) == 17280
    assert Counter(stage for stage in stages if stage) == Counter(
        {stage: 2 * n for stage, n in Counter(allocation.values()).items()}
    )

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    pad = tok.pad_token_id
    formatted = {name: trainer.format_rows(items, tok, character_inputs=True)
                 for name, items in {"train": rows, **tests}.items()}
    prompt_width = max(len(prompt) for items in formatted.values() for prompt in items[0])
    data = {name: trainer.as_tensor(items, pad, prompt_width, device)
            for name, items in formatted.items()}
    token_ids = [tok.encode(c, add_special_tokens=False) for c in trainer.CHARS]
    assert all(len(ids) == 1 for ids in token_ids)
    assert len({ids[0] for ids in token_ids}) == len(token_ids)
    tokens = torch.tensor([ids[0] for ids in token_ids], device=device)
    selectors = tokens[[trainer.CHARS.index(c) for c in "123"]]
    train = data.pop("train")
    stages = torch.tensor(stages, device=device)
    compound = stages.ne(0)
    assert torch.equal(compound, train["valid"][:, -1])
    truth = train["states"].reshape(-1, 3, WIDTH)
    prompts = train["inputs"]
    primary_stage = compound.long() * 2
    primary_prompts = torch.cat((prompts, selectors[primary_stage, None]), dim=1)
    primary_target = truth[torch.arange(len(rows), device=device), primary_stage]

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    model.get_input_embeddings().requires_grad_(False)
    model.get_output_embeddings().requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=3e-5, fused=True)
    shuffle_seed = 43600 + args.seed if args.shuffle_seed is None else args.shuffle_seed
    shuffle = torch.Generator(device=device).manual_seed(shuffle_seed)
    hardware = torch.cuda.get_device_properties(device)
    print(args.seed, args.arm, hardware.name, hardware.uuid, dict(exposures), flush=True)

    checkpoints = {}
    updates = 0
    training_tokens = 0
    label_tokens = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for idx in torch.randperm(len(rows), device=device, generator=shuffle).split(BATCH):
            auxiliary_idx = idx[compound[idx]]
            auxiliary_stage = stages[auxiliary_idx] - 1
            auxiliary_prompts = torch.cat(
                (prompts[auxiliary_idx], selectors[auxiliary_stage, None]), dim=1
            )
            inputs = torch.cat((primary_prompts[idx], auxiliary_prompts))
            target = torch.cat((primary_target[idx], truth[auxiliary_idx, auxiliary_stage]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = trainer.train_scores(model, tokens, inputs, target, pad)
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
            label_tokens += target.numel()
            training_tokens += inputs.numel() + target.size(0) * (WIDTH - 1)
        if epoch in (1, EPOCHS):
            checkpoints[epoch] = {name: evaluate(model, tokens, part, selectors, pad)
                                  for name, part in data.items()}
        print(epoch, updates, float(loss.detach()), round(time.perf_counter() - start, 1), flush=True)

    assert label_tokens == 196992 * EPOCHS and updates == 540 * EPOCHS
    result = {
        "dataset": metadata, "arm": args.arm, "model": MODEL, "epochs": EPOCHS,
        "updates": updates, "batch_size": BATCH, "original_rows_per_epoch": len(rows),
        "prompt_width_with_query": prompt_width + 1, "forward_tokens_total": training_tokens,
        "label_tokens_total": label_tokens, "shuffle_seed": shuffle_seed,
        "allocation_seed": 48700 + args.seed,
        "random_seed": args.random_seed,
        "unique_intermediate_labels": dict(Counter(allocation.values())),
        "label_exposures_per_epoch": dict(exposures),
        "allocation_by_middle": {
            op: dict(Counter(stage for (_, ops), stage in allocation.items() if ops[1] == op))
            for op, *_ in BANKS[1]
        },
        "allocation_sha256": fingerprint(list(allocation.items())),
        "ordered_training_rows_sha256": fingerprint(rows),
        "ordered_test_rows_sha256": {name: fingerprint(part) for name, part in tests.items()},
        "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers_version,
        "gpu": hardware.name, "gpu_uuid": str(hardware.uuid),
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_s": round(time.perf_counter() - start, 3), "metrics": checkpoints,
    }
    payload = json.dumps(result, indent=2) + "\n"
    with args.output.open("x") as file:
        file.write(payload)
    print("done", args.seed, args.arm, result["elapsed_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--policy", type=Path, default=ROOT / "7_1_policy.json")
    train = commands.add_parser("train")
    train.add_argument("--policy", type=Path, default=ROOT / "7_1_policy.json")
    train.add_argument("--seed", type=int, choices=HOLDOUT, required=True)
    train.add_argument("--arm", choices=ARMS, required=True)
    train.add_argument("--shuffle-seed", type=int)
    train.add_argument("--random-seed", type=int)
    train.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_policy(args.policy)
    else:
        run(args)
