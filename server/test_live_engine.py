"""Self-check: live_engine.stream_generate must match engine.generate exactly.

For one image it runs the streaming generator and the offline reference with a
fresh batch each time and asserts identical token ids:

  * policy 0..5 forced, 2 tokens each
  * policy "eye", 6 tokens
  * each singleton subset, 2 tokens, against its original forced policy
  * five multi-action subsets, 6 tokens, against independently masked Eye

Usage (defaults to CPU, a few minutes on this machine)::

    python test_live_engine.py
    python test_live_engine.py --image path\\to\\photo.jpg --device cpu
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

OCTOPUS_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = Path(__file__).resolve().parent
for path in (str(SERVER_DIR), str(OCTOPUS_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from lfm_octopus.engine import METHODS, Decoder, Eye, generate  # noqa: E402

import live_engine  # noqa: E402

MODEL = os.environ.get("STARFISH_MODEL", "LiquidAI/LFM2.5-VL-450M")
EYE = os.environ.get("STARFISH_EYE", str(OCTOPUS_ROOT / "weights" / "eye.pt"))
PROMPT = "Describe this image."
SEED = 1208


def synthetic_image(size: int = 384) -> Image.Image:
    """Deterministic colourful image: enough structure for the vision tower."""
    image = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(image)
    for y in range(size):
        draw.line([(0, y), (size - 1, y)], fill=(24 + y // 4, 32 + y // 6, 64 + y // 8))
    draw.ellipse((size * .22, size * .20, size * .78, size * .62), fill=(240, 180, 60))
    draw.rectangle((size * .15, size * .78, size * .85, size * .89), fill=(30, 140, 90))
    draw.text((size * .05, size * .05), "OCTOPUS", fill=(255, 255, 255))
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--eye", default=EYE)
    parser.add_argument("--image", default=None, help="use this image instead of the synthetic one")
    parser.add_argument("--eye-tokens", type=int, default=6)
    parser.add_argument("--forced-tokens", type=int, default=2)
    args = parser.parse_args()

    if args.image:
        with Image.open(args.image) as handle:
            picture = handle.convert("RGB")
        source = args.image
    else:
        picture = synthetic_image()
        source = f"synthetic {picture.size[0]}x{picture.size[1]}"
    print(f"image: {source}", flush=True)

    print(f"loading Decoder({args.device}) ...", flush=True)
    started = time.perf_counter()
    decoder = Decoder(device=args.device, model_path=args.model)
    eye = Eye(decoder.hidden_size).to(decoder.device).eval()
    eye.load_state_dict(torch.load(args.eye, map_location=decoder.device, weights_only=True))
    print(f"loaded in {time.perf_counter() - started:.1f}s "
          f"(hidden={decoder.hidden_size}, methods={len(METHODS)})", flush=True)

    failures: list[str] = []

    def stream(policy, tokens, allowed_actions=None):
        batch = decoder.batch([picture], [PROMPT], [SEED])
        started = time.perf_counter()
        events = list(live_engine.stream_generate(
            batch, policy, eye=eye, seed=SEED, max_tokens=tokens,
            allowed_actions=allowed_actions))
        elapsed = time.perf_counter() - started
        steps = [event for event in events if event["type"] == "step"]
        return steps, events[-1], elapsed

    class RestrictedEye:
        def __init__(self, subset):
            self.subset = subset

        def __call__(self, hidden):
            logits = eye(hidden).clone()
            # Independent reference: do not reuse the new distribution helper.
            for index in range(len(METHODS)):
                if index not in self.subset:
                    logits[:, index] = -torch.inf
            return logits

    def reference(policy, tokens, allowed_actions=None):
        batch = decoder.batch([picture], [PROMPT], [SEED])
        started = time.perf_counter()
        reference_eye = eye if policy == "eye" else None
        if allowed_actions is not None:
            if len(allowed_actions) == 1:
                policy = allowed_actions[0]
                reference_eye = None
            else:
                reference_eye = RestrictedEye(allowed_actions)
        result = generate(batch, policy, eye=reference_eye,
                          seed=SEED, max_tokens=tokens)[0]
        return result, time.perf_counter() - started

    def check(policy, tokens, allowed_actions=None):
        steps, done, elapsed = stream(policy, tokens, allowed_actions)
        result, ref_elapsed = reference(policy, tokens, allowed_actions)
        live_ids = [step["token_id"] for step in steps]
        ref_ids = list(result["tokens"])
        live_actions = [step["action"] for step in steps]
        ref_actions = list(result["actions"])
        ok = live_ids == ref_ids and live_actions == ref_actions
        per_token = [step["ms"] for step in steps]
        forwards = [step["forwards"] for step in steps]
        label = "eye" if policy == "eye" else f"{policy} ({METHODS[policy]})"
        if allowed_actions is not None:
            label += f" subset={allowed_actions}"
        for step in steps:
            subset = allowed_actions if allowed_actions is not None else list(range(len(METHODS)))
            assert step["action"] in subset
            assert abs(sum(step["router_probs"]) - 1.) < 1e-12
            assert all(step["router_probs"][index] == 0 for index in range(len(METHODS)) if index not in subset)
            if policy == "eye":
                assert step["action"] == step["router_choice"]
        print(f"\npolicy {label} x{tokens} tokens")
        print(f"  live  ids={live_ids} forwards={forwards} actions="
              f"{[step['action_name'] for step in steps]}")
        print(f"  ref   ids={ref_ids} actions={ref_actions}")
        print(f"  match={ok}  live {elapsed:.2f}s  ref {ref_elapsed:.2f}s  "
              f"per-step ms={[round(ms, 1) for ms in per_token]}")
        print(f"  caption: {done['caption']!r}")
        assert done["tokens"] == len(live_ids), "done.tokens disagrees with step count"
        assert done["forwards_total"] == sum(forwards), "forwards_total disagrees with steps"
        assert done["forwards_fixed_cd"] == 2 * len(live_ids)
        assert done["type"] == "done"
        if not ok:
            failures.append(f"{label}: live={live_ids} ref={ref_ids}; "
                            f"live_actions={live_actions} ref_actions={ref_actions}")
        return ok

    for method in range(len(METHODS)):
        check(method, args.forced_tokens)
    check("eye", args.eye_tokens)
    for method in range(len(METHODS)):
        check("eye", args.forced_tokens, [method])
    for subset in ([0, 2, 4], [1, 2, 3], [0, 5], [4, 5], [0, 1, 5]):
        check("eye", args.eye_tokens, subset)

    print("\n=== summary ===")
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        print(f"{len(failures)} mismatch(es)")
        return 1
    print("OK: 7 original policies + 6 singleton subsets + 5 multi-action subsets "
          "match engine.generate token-for-token; selected probabilities sum to 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
