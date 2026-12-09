import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import random
import re
from tarfile import open as open_tar
from threading import local
from time import sleep
from zipfile import ZipFile

from nltk.stem import WordNetLemmatizer
from PIL import Image
import requests

PROMPT = "Describe this image."
SEED = 1208
COUNTS = {"train": 800, "validation": 150, "test": 200}
COCO_IMAGES = (
    "https://tools.mindspore.cn/dataset/workspace/mindspore_dataset/coco/coco2014/val2014/",
    "https://cocodataset.s3.amazonaws.com/val2014/",
    "https://s3.amazonaws.com/cocodataset/val2014/",
    "https://images.cocodataset.org/val2014/",
)
AMBER = "amber"
SOURCE = local()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def make_manifest(coco_metadata, amber_queries):
    coco = {}
    for sample in read_json(coco_metadata):
        image_id = int(sample["id_t"])
        coco[image_id] = {"id": image_id, "image": sample["image"], "question": PROMPT}
    amber = {int(q["id"]): {"id": int(q["id"]), "image": q["image"], "question": PROMPT}
             for q in read_json(amber_queries)}
    coco_rows = random.Random(SEED).sample([coco[key] for key in sorted(coco)], COUNTS["train"] + COUNTS["validation"])
    return {
        "seed": SEED,
        "train": coco_rows[:COUNTS["train"]],
        "validation": coco_rows[COUNTS["train"]:],
        "test": random.Random(SEED).sample([amber[key] for key in sorted(amber)], COUNTS["test"]),
    }


def download_coco(image_dir, image_name):
    dest = image_dir / image_name
    if dest.exists():
        return
    if not hasattr(SOURCE, "session"):
        SOURCE.session = requests.Session()
    for attempt in range(3):
        for base in COCO_IMAGES:
            try:
                response = SOURCE.session.get(base + image_name, timeout=(6, 24))
                response.raise_for_status()
                if not response.content.startswith(b"\xff\xd8"):
                    raise ValueError(f"Unexpected data for {image_name}")
                pending = dest.with_suffix(".part")
                pending.write_bytes(response.content)
                pending.replace(dest)
                return
            except (requests.RequestException, ValueError) as exc:
                error = exc
        sleep(attempt + 1)
    raise RuntimeError(f"Could not download {image_name}") from error


def prepare(root, metadata):
    amber = root / "inputs" / AMBER
    coco = root / "inputs" / "coco"
    manifest_path = root / "manifest.json"
    manifest = make_manifest(metadata, amber / "data" / "query" / "query_generative.json")
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("The stored split differs from the requested manifest")
    write_json(manifest_path, manifest)
    annotations = read_json(amber / "data" / "annotations.json")
    amber_dir = amber / "images"
    amber_dir.mkdir(exist_ok=True)
    with ZipFile(amber / "images.zip") as archive:
        entries = {Path(entry).name: entry for entry in archive.namelist()}
        for row in manifest["test"]:
            if annotations[row["id"] - 1]["type"] != "generative":
                raise ValueError(f"AMBER ID {row['id']} is outside the generative task")
            output = amber_dir / row["image"]
            if not output.exists():
                output.write_bytes(archive.read(entries[output.name]))
    image_dir = coco / "images"
    image_dir.mkdir(exist_ok=True)
    rows = manifest["train"] + manifest["validation"]
    coco_tar = coco / "val2014.tar"
    if coco_tar.exists():
        missing = {row["image"] for row in rows if not (image_dir / row["image"]).exists()}
        if missing:
            with open_tar(coco_tar, "r|*") as archive:
                for entry in archive:
                    name = Path(entry.name).name
                    if name in missing and entry.isfile():
                        with archive.extractfile(entry) as image:
                            pending = (image_dir / name).with_suffix(".part")
                            pending.write_bytes(image.read())
                            pending.replace(image_dir / name)
                        missing.remove(name)
                        if not missing:
                            break
        if missing:
            raise RuntimeError(f"The COCO archive is missing {len(missing)} selected images")
    else:
        with ThreadPoolExecutor(max_workers=20) as pool:
            list(pool.map(lambda row: download_coco(image_dir, row["image"]), rows))
    print(f"COCO images available: {len(rows)}/{len(rows)}", flush=True)
    return manifest


def images_for(rows, image_dir):
    images = []
    for row in rows:
        with Image.open(image_dir / row["image"]) as image:
            images.append(image.convert("RGB"))
    return images


class CocoChair:
    def __init__(self, directory, ids):
        self.lemmas = WordNetLemmatizer()
        self.aliases = {}
        for line in (directory / "synonyms.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                names = [name.strip() for name in line.split(",")]
                self.aliases.update(dict.fromkeys(names, names[0]))
        self.aliases.update({"bow tie": "tie", "toilet seat": "toilet", "wine glas": "wine glass"})
        self.ignored_phrases = {"train track", "home plate"}
        self.max_phrase = max(len(name.split()) for name in self.aliases)
        self.truth = {image_id: set() for image_id in ids}
        annotations = directory / "annotations"
        instances = read_json(annotations / "instances_val2014.json")
        categories = {c["id"]: self.aliases.get(c["name"], c["name"]) for c in instances["categories"]}
        for ann in instances["annotations"]:
            if ann["image_id"] in self.truth:
                self.truth[ann["image_id"]].add(categories[ann["category_id"]])
        del instances
        for ann in read_json(annotations / "captions_val2014.json")["annotations"]:
            if ann["image_id"] in self.truth:
                self.truth[ann["image_id"]].update(self.objects(ann["caption"]))

    @lru_cache(maxsize=8192)
    def lemma(self, word):
        return self.lemmas.lemmatize(word)

    def objects(self, caption):
        words = re.findall(r"[a-z]+", caption.lower())
        lemmas = [self.lemma(word) for word in words]
        found = []
        start = 0
        while start < len(words):
            matched = False
            for size in range(min(self.max_phrase, len(words) - start), 0, -1):
                raw = " ".join(words[start:start + size])
                normalized = " ".join(lemmas[start:start + size])
                if raw in self.ignored_phrases or normalized in self.ignored_phrases:
                    matched = True
                else:
                    label = self.aliases.get(raw, self.aliases.get(normalized))
                    matched = label is not None
                    if matched:
                        found.append(label)
                if matched:
                    start += size
                    break
            if not matched:
                start += 1
        if "toilet" in found:
            found = [word for word in found if word != "seat"]
        return found

    def score(self, image_id, caption):
        objects = self.objects(caption)
        truth = self.truth[image_id]
        covered = set(objects) & truth
        return {
            "mentions": len(objects), "hallucinated": sum(obj not in truth for obj in objects),
            "covered": len(covered), "truth": len(truth),
        }


def aggregate(scores):
    count = len(scores)
    mentions = sum(s["mentions"] for s in scores)
    truth = sum(s["truth"] for s in scores)
    return {
        "CHAIRi": 100 * sum(s["hallucinated"] for s in scores) / max(mentions, 1),
        "CHAIRs": 100 * sum(s["hallucinated"] > 0 for s in scores) / max(count, 1),
        "Cover": 100 * sum(s["covered"] for s in scores) / max(truth, 1),
        "count": count,
    }


def preference(candidates):
    # A preferred description must cover at least as many real classes, include a
    # grounded class, and strictly reduce hallucinations or increase coverage.
    pairs = []
    for chosen in candidates:
        score = chosen["score"]
        if score["covered"] == 0:
            continue
        for rejected in candidates:
            other = rejected["score"]
            if chosen["actions"] == rejected["actions"]:
                continue
            if score["covered"] < other["covered"] or score["hallucinated"] > other["hallucinated"]:
                continue
            reduced = other["hallucinated"] - score["hallucinated"]
            gained = score["covered"] - other["covered"]
            if reduced or gained:
                pairs.append(((reduced, gained, score["covered"], -score["hallucinated"]), chosen, rejected))
    if not pairs:
        return None
    _, chosen, rejected = max(pairs, key=lambda pair: pair[0])
    return {"chosen": chosen, "rejected": rejected}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Freeze the COCO/AMBER split and extract selected images")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--coco-metadata", type=Path, default=Path("data/train_all_idt.json"))
    args = parser.parse_args()
    prepare(args.root.resolve(), args.coco_metadata)
