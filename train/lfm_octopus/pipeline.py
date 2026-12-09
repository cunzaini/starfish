import argparse
from collections import Counter
from functools import lru_cache
import importlib.util
from pathlib import Path
import random
import re
from time import monotonic
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .data import CocoChair, aggregate, images_for, preference, read_json, write_json
from .engine import Decoder, Eye, METHODS, State, generate

VARIANTS = (*METHODS, "OCTOPUS")
BASELINE = "No action"


def batches(rows, size):
    return [rows[start:start + size] for start in range(0, len(rows), size)]


def batch_input(decoder, rows, directory):
    return decoder.batch(images_for(rows, directory),
                         [row["question"] for row in rows],
                         [row["id"] for row in rows])


@torch.no_grad()
def verify_baseline(decoder, rows, directory):
    batch = batch_input(decoder, rows, directory)
    inputs = decoder.tokenize_prompt(batch.images, batch.questions)
    prompt = batch.get("original")
    empty = torch.empty((len(rows), 0), dtype=torch.long, device=decoder.device)
    hidden = decoder.forward(prompt, empty, State()).last_hidden_state[:, -1]
    own = decoder.model.lm_head(hidden).float()
    expected = decoder.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    torch.testing.assert_close(own, expected, rtol=.03, atol=.20)
    assert torch.equal(own.argmax(dim=-1), expected.argmax(dim=-1))
    print("Native/adapter first-token logits verified", flush=True)


def rollout_batch(decoder, group, scorer, directory, index):
    batch = batch_input(decoder, group, directory)
    outcomes = []
    for route in range(10):
        action = route if route < len(METHODS) else "mixed"
        trajectories = generate(batch, action, seed=1208 + index * 100 + route, sample=True)
        outcomes.append(trajectories)
    records = []
    for row, candidates in zip(group, zip(*outcomes, strict=True), strict=True):
        for candidate in candidates:
            candidate["score"] = scorer.score(row["id"], candidate["caption"])
        records.append({"id": row["id"], "pair": preference(candidates), "candidates": candidates})
    return records


def collect(decoder, manifest, scorer, root, batch_size):
    rows = sorted(manifest["train"], key=lambda row: row["image"])
    images = root / "inputs" / "coco" / "images"
    experiments = batches(rows, batch_size)
    chosen_count = 0
    start = monotonic()
    for index, group in enumerate(experiments):
        output = root / "rollouts" / f"{index:04d}.json"
        if output.exists():
            records = read_json(output)
            if [r["id"] for r in records] != [r["id"] for r in group]:
                raise ValueError("Batch size or train manifest changed while resuming rollouts")
        else:
            records = rollout_batch(decoder, group, scorer, images, index)
            write_json(output, records)
        chosen_count += sum(record["pair"] is not None for record in records)
        print(f"Rollouts {min((index + 1) * batch_size, len(rows))}/{len(rows)} images, "
              f"{chosen_count} preferences, {monotonic() - start:.1f} s", flush=True)
    return chosen_count


def save_weights(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".part")
    torch.save(payload, pending)
    pending.replace(path)


def prepare_features(decoder, manifest, root, batch_size):
    images = root / "inputs" / "coco" / "images"
    by_id = {row["id"]: row for row in manifest["train"]}
    feature_paths = []
    for file in sorted((root / "rollouts").glob("*.json")):
        output = root / "features" / file.with_suffix(".pt").name
        feature_paths.append(output)
        if output.exists():
            continue
        examples = [r for r in read_json(file) if r["pair"] is not None]
        records = []
        for group in batches(examples, batch_size):
            rows = [by_id[r["id"]] for r in group]
            batch = batch_input(decoder, rows, images)
            chosen = [r["pair"]["chosen"] for r in group]
            rejected = [r["pair"]["rejected"] for r in group]
            feat_c = decoder.features(batch, [r["tokens"] for r in chosen])
            feat_r = decoder.features(batch, [r["tokens"] for r in rejected])
            for i in range(len(group)):
                act_c = torch.tensor(chosen[i]["actions"], dtype=torch.long)
                act_r = torch.tensor(rejected[i]["actions"], dtype=torch.long)
                keep = min(len(act_c), len(act_r))
                records.append((feat_c[i, :keep].clone(), act_c[:keep].clone(),
                                feat_r[i, :keep].clone(), act_r[:keep].clone()))
        save_weights(output, records)
    return feature_paths


def action_logp(eye, features, actions, device):
    states = pad_sequence(features, batch_first=True).to(device)
    labels = pad_sequence(actions, batch_first=True, padding_value=-1).to(device)
    logp = eye(states).log_softmax(-1)
    selected = logp.gather(-1, labels.clamp_min(0)[..., None]).squeeze(-1)
    return (selected * (labels >= 0)).sum(-1)


def decode_prediction_batch(decoder, group, directory, action, eye):
    try:
        return generate(batch_input(decoder, group, directory), action, eye=eye)
    except torch.OutOfMemoryError:
        if len(group) < 2:
            raise
    torch.cuda.empty_cache()
    midpoint = len(group) // 2
    print(f"Attention/vision memory limit, splitting {len(group)} images", flush=True)
    return (decode_prediction_batch(decoder, group[:midpoint], directory, action, eye)
            + decode_prediction_batch(decoder, group[midpoint:], directory, action, eye))


def run_predictions(decoder, rows, directory, output, action, batch_size, eye=None):
    if output.exists():
        results = read_json(output)
    else:
        results = []
    if [x["id"] for x in results] != [x["id"] for x in rows[:len(results)]]:
        raise ValueError(f"Prediction order does not match the split in {output}")
    start = monotonic()
    for group in batches(rows[len(results):], batch_size):
        trajectories = decode_prediction_batch(decoder, group, directory, action, eye)
        results.extend({**track, **row} for row, track in zip(group, trajectories, strict=True))
        write_json(output, results)
        print(f"{output.stem}: {len(results)}/{len(rows)} images, {monotonic() - start:.1f} s", flush=True)
    return results


def run_fixed_predictions(decoder, rows, directory, output, variants, batch_size):
    files = {method: output / f"{method.lower().replace(' ', '_')}.json" for method in variants}
    results = {method: read_json(file) if file.exists() else [] for method, file in files.items()}
    for method, records in results.items():
        if [r["id"] for r in records] != [row["id"] for row in rows[:len(records)]]:
            raise ValueError(f"Prediction order does not match the split for {method}")
    start_time = monotonic()
    for start in range(0, len(rows), batch_size):
        group = rows[start:start + batch_size]
        end = start + len(group)
        batch = None
        for method in variants:
            records = results[method]
            if len(records) >= end:
                continue
            action = METHODS.index(method)
            pending = rows[len(records):end]
            if len(records) == start:
                if batch is None:
                    batch = batch_input(decoder, group, directory)
                try:
                    tracks = generate(batch, action)
                except torch.OutOfMemoryError:
                    batch = None
                    tracks = None
            else:
                tracks = None
            if tracks is None:
                torch.cuda.empty_cache()
                tracks = decode_prediction_batch(decoder, pending, directory, action, None)
            records.extend({**track, **row} for row, track in zip(pending, tracks, strict=True))
            write_json(files[method], records)
            print(f"{files[method].stem}: {end}/{len(rows)} images, {monotonic() - start_time:.1f} s", flush=True)


def objective(metrics):
    return metrics["Cover"] - metrics["CHAIRi"]


def train_eye(decoder, manifest, scorer, root, batch_size, epochs):
    torch.manual_seed(1208)
    paths = prepare_features(decoder, manifest, root, batch_size)
    examples = [record for file in paths for record in torch.load(file, weights_only=True)]
    if not examples:
        raise RuntimeError("None of the COCO captions yielded a valid action preference")
    eye = Eye(decoder.hidden_size).to(decoder.device)
    optimizer = torch.optim.AdamW(eye.parameters(), lr=2e-4)
    directory = root / "inputs" / "coco" / "images"
    rows = manifest["validation"]
    validation = root / "validation"
    raw = run_predictions(decoder, rows, directory, validation / "no_action.json", 0, batch_size)
    validation_stats = {"No action": aggregate([scorer.score(r["id"], r["caption"]) for r in raw]), "epochs": []}
    best_metric = -float("inf")
    for epoch in range(1, epochs + 1):
        checkpoint = root / "checkpoints" / f"epoch_{epoch}.pt"
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location=decoder.device, weights_only=True)
            eye.load_state_dict(saved["eye"])
            optimizer.load_state_dict(saved["optimizer"])
            mean_loss = saved["loss"]
        else:
            eye.train()
            order = random.Random(1208 + epoch).sample(examples, len(examples))
            total = 0.
            for group in batches(order, 32):
                hc, ac, hr, ar = zip(*group, strict=True)
                chosen = action_logp(eye, hc, ac, decoder.device)
                rejected = action_logp(eye, hr, ar, decoder.device)
                loss = -F.logsigmoid(.1 * (chosen - rejected)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(eye.parameters(), 1.)
                optimizer.step()
                total += loss.item() * len(group)
            mean_loss = total / len(examples)
            save_weights(checkpoint, {"eye": eye.state_dict(), "optimizer": optimizer.state_dict(), "loss": mean_loss})
        eye.eval()
        predictions = run_predictions(decoder, rows, directory, validation / f"epoch_{epoch}.json", "eye",
                                      batch_size, eye)
        stats = aggregate([scorer.score(p["id"], p["caption"]) for p in predictions])
        counts = Counter(METHODS[action] for row in predictions for action in row["actions"])
        validation_stats["epochs"].append({"epoch": epoch, "loss": mean_loss, "metrics": stats, "actions": dict(counts)})
        if objective(stats) > best_metric:
            best_metric = objective(stats)
            validation_stats["best_epoch"] = epoch
            save_weights(root / "eye.pt", eye.state_dict())
        write_json(validation / "metrics.json", validation_stats)
        print(f"Epoch {epoch} validation: {stats}, actions {dict(counts)}", flush=True)
    eye.load_state_dict(torch.load(root / "eye.pt", map_location=decoder.device, weights_only=True))
    return eye.eval(), validation_stats


def amber_evaluator(root):
    # Reuse the official evaluator, caching only its repeatable text/similarity calls.
    amber_dir = root / "inputs" / "amber"
    code = importlib.util.spec_from_file_location("official_amber_eval", amber_dir / "inference.py")
    module = importlib.util.module_from_spec(code)
    code.loader.exec_module(module)
    module.nlp = lru_cache(maxsize=4096)(module.nlp)
    module.extract_nouns = lru_cache(maxsize=4096)(module.extract_nouns)
    module.check_synonyms_word = lru_cache(maxsize=100000)(module.check_synonyms_word)
    return module, amber_dir


def score_amber(module, amber_dir, input_path):
    from contextlib import redirect_stdout
    from io import StringIO

    data = amber_dir / "data"
    args = SimpleNamespace(
        word_association=data / "relation.json",
        safe_words=data / "safe_words.txt",
        annotation=data / "annotations.json",
        metrics=data / "metrics.txt",
        inference_data=input_path,
        evaluation_type="g",
        similarity_score=.8,
    )
    module.args = args
    with redirect_stdout(StringIO()) as output:
        module.main(args)
    values = dict(re.findall(r"(?m)^\s*(CHAIR|Cover|Hal|Cog)\s*:\s*([\d.]+)", output.getvalue()))
    if set(values) != {"CHAIR", "Cover", "Hal", "Cog"}:
        raise RuntimeError(f"Unexpected AMBER evaluator output: {output.getvalue()}")
    return {key: float(value) for key, value in values.items()}


def test(decoder, eye, rows, root, batch_size, variants=VARIANTS, output=None, attention_batch_size=4,
         reuse_images=False):
    amber = root / "inputs" / "amber"
    output = output or root / "test"
    if reuse_images:
        run_fixed_predictions(decoder, rows, amber / "images", output, variants, batch_size)
    result_file = output / "metrics.json"
    metrics = read_json(result_file) if result_file.exists() else {}
    evaluator = None
    for method in variants:
        name = method.lower().replace(" ", "_")
        test_batch_size = min(batch_size, attention_batch_size) if method in ("AvisC", "OCTOPUS") else batch_size
        action = "eye" if method == "OCTOPUS" else METHODS.index(method)
        records = run_predictions(decoder, rows, amber / "images", output / f"{name}.json",
                                  action, test_batch_size, eye)
        prepared = [{"id": record["id"], "response": record["caption"]} for record in records]
        official = output / "official_input" / f"{name}.json"
        write_json(official, prepared)
        if method not in metrics:
            if evaluator is None:
                evaluator = amber_evaluator(root)
            metrics[method] = score_amber(*evaluator, official)
            write_json(result_file, metrics)
        print(f"AMBER {method}: {metrics[method]}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run OCTOPUS caption generation with LFM2.5-VL-450M")
    parser.add_argument("--root", type=Path, required=True, help="Directory containing prepared inputs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1:
        parser.error("batch-size and epochs must be positive")
    root = args.root.resolve()
    manifest = read_json(root / "manifest.json")
    expected = {"train": 800, "validation": 150, "test": 200}
    for split, size in expected.items():
        if len({row["id"] for row in manifest[split]}) != size or len(manifest[split]) != size:
            raise ValueError(f"Invalid {split} split size")
    train_val = [row["id"] for split in ("train", "validation") for row in manifest[split]]
    if len(set(train_val)) != len(train_val):
        raise ValueError("COCO train and validation IDs overlap")
    scorer = CocoChair(root / "inputs" / "coco", train_val)
    decoder = Decoder()
    print(f"Model ready on {torch.cuda.get_device_name()}", flush=True)
    pair_count = collect(decoder, manifest, scorer, root, args.batch_size)
    print(f"Collected preferences for {pair_count} of 800 COCO images", flush=True)
    eye, validation = train_eye(decoder, manifest, scorer, root, args.batch_size, args.epochs)
    metrics = test(decoder, eye, manifest["test"], root, args.batch_size)
    write_json(root / "results.json", {
        "model": "LiquidAI/LFM2.5-VL-450M", "splits": expected, "seed": manifest["seed"],
        "train_pairs": pair_count, "validation": validation, "amber": metrics,
    })


if __name__ == "__main__":
    main()
