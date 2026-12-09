"""Step-by-step OCTOPUS decoding for a batch of exactly one image.

This module reproduces the greedy path of ``lfm_octopus.engine.generate``
(see OCTOPUS/lfm_octopus/engine.py) one token at a time so a browser can watch
the router and the contrastive branches while they happen:

* the same ``State`` dictionary per branch, with the lazy KV-cache catch-up
  performed by ``Decoder.forward`` when a previously unused branch first
  appears (no cache -> the whole prompt is re-encoded, then only the new
  suffix is fed afterwards);
* the same attention rule when all actions are enabled; restricted routing
  only requests eager attention while AvisC is enabled and ``blind`` unknown;
* ``blind_prompt`` built from the attentions of the step's *original*
  forward, exactly once;
* plausibility mask ``raw >= max(raw) + log(.1)`` for AvisC/VCD/M3ID/ICD;
* M3ID ``alpha = expm1(.02 * (step + 1))``;
* MFCD high/low branches with ``jsd_weight`` and the entropy-threshold mask;
* final ``scores.argmax()``.

Everything the offline engine computes is imported from
``lfm_octopus.engine`` -- only the imperative per-step bookkeeping is
reproduced here.  ``sys.path`` must already contain ``OCTOPUS_ROOT`` (the
caller -- ``server.py`` / ``test_live_engine.py`` -- inserts it).

With all actions enabled, token ids match the offline generator on tested
inputs/settings. Restricted subsets are checked against independently masked
reference routing in ``test_live_engine.py``; no universal quality guarantee.
"""

from __future__ import annotations

import math
import time

import torch

from lfm_octopus.engine import (
    METHODS,
    State,
    blind_prompt,
    jsd_weight,
)

# Branches whose KV cache is kept, mirroring engine.generate().
BRANCHES = ("original", "avisc", "vcd", "m3id", "icd", "low", "high")

# Human readable negative branches per method index (what the UI shows).
NEGATIVE_NAMES = {
    0: (),
    1: ("blind",),
    2: ("vcd",),
    3: ("m3id",),
    4: ("icd",),
    5: ("high", "low"),
}

# methods 1..4 map to batch prompt names / state keys; 1 is the blind prompt.
STATE_NAMES = {1: "avisc", 2: "vcd", 3: "m3id", 4: "icd"}

DEFAULT_SEED = 1208
DEFAULT_MAX_TOKENS = 64
DEFAULT_TOPK = 5


def _r4(value) -> float:
    """Plain JSON-friendly float rounded to 4 decimals."""
    return round(float(value), 4)


def normalise_policy(policy):
    """Return ``"eye"`` or an ``int`` in ``range(len(METHODS))``."""
    if isinstance(policy, str):
        text = policy.strip().lower()
        if text == "eye":
            return "eye"
        try:
            policy = int(text)
        except ValueError:
            raise ValueError(f"Unknown policy {policy!r}: use 'eye' or 0..{len(METHODS) - 1}") from None
    if isinstance(policy, bool) or not isinstance(policy, int):
        raise ValueError(f"Unknown policy {policy!r}: use 'eye' or 0..{len(METHODS) - 1}")
    if not 0 <= policy < len(METHODS):
        raise ValueError(f"Unknown policy {policy!r}: use 'eye' or 0..{len(METHODS) - 1}")
    return policy


def _decode_delta(tokenizer, ids, previous):
    """Incremental text for ``ids`` given the text already emitted."""
    full = tokenizer.decode(ids, skip_special_tokens=True)
    delta = full[len(previous):] if full.startswith(previous) else full
    return full, delta


def normalise_allowed_actions(actions=None):
    """Validate a nonempty action subset; omitted means all trained classes."""
    if actions is None:
        return tuple(range(len(METHODS)))
    if not isinstance(actions, (list, tuple)) or not actions:
        raise ValueError("allowed_actions must be a nonempty list of action indices 0..5")
    for action in actions:
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < len(METHODS):
            raise ValueError("allowed_actions must contain only integer action indices 0..5")
    return tuple(sorted(set(actions)))


def router_distribution(logits, allowed_actions):
    """Mask excluded logits before softmax, retaining original class indices.

    This is p(a | a in the selected subset), not a new router or new weights.
    Softmax over logits avoids underflow when all selected raw probabilities
    would be tiny. Double precision is used for the displayed probability sum.
    """
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., list(allowed_actions)] = True
    restricted = logits.masked_fill(~mask, -torch.inf)
    return restricted.double().softmax(-1), restricted.argmax(-1)


class _Runner:
    """Holds the generation state for one batch of one image."""

    def __init__(self, batch, policy, eye, max_tokens, topk, allowed_actions=None):
        self.batch = batch
        self.decoder = batch.decoder
        self.policy = normalise_policy(policy)
        self.forced = isinstance(self.policy, int)
        self.allowed_actions = normalise_allowed_actions(allowed_actions)
        if self.forced and self.policy not in self.allowed_actions:
            raise ValueError("forced policy must be included in allowed_actions")
        self.eye = eye
        if not self.forced and eye is None:
            raise ValueError("policy 'eye' requires the router weights (eye=...)")
        self.max_tokens = max_tokens
        self.topk = topk

        self.original = batch.get("original")
        batch_size = self.original.mask.shape[0]
        if batch_size != 1:
            raise ValueError(f"stream_generate only supports batch size 1, got {batch_size}")
        self.device = self.decoder.device
        self.tokenizer = self.decoder.processor.tokenizer

        self.suffix = torch.empty((1, 0), dtype=torch.long, device=self.device)
        self.states = {name: State() for name in BRANCHES}
        self.blind = None

        self.tokens: list[int] = []
        self.text = ""
        self.forwards = 0
        self.action_counts = {name: 0 for name in METHODS}
        self.started = time.perf_counter()

    # -- one decoding step -------------------------------------------------
    @torch.no_grad()
    def step(self, step: int) -> dict:
        start = time.perf_counter()
        decoder = self.decoder
        selected = self.policy
        forced = self.forced
        active = {selected} if forced else None
        need_attention = self.blind is None and (
            1 in active if forced else 1 in self.allowed_actions
        )

        result = decoder.forward(
            self.original, self.suffix, self.states["original"], attention=need_attention
        )
        forwards = 1
        hidden = result.last_hidden_state[:, -1]
        raw = decoder.model.lm_head(hidden).float()

        router_logits = self.eye(hidden) if self.eye is not None else None
        router_probs = None
        router_choice = None
        if router_logits is not None:
            probabilities, choices = router_distribution(router_logits, self.allowed_actions)
            router_probs = probabilities[0].tolist()
            router_choice = int(choices[0])

        if forced:
            action_ids = torch.full((1,), selected, device=self.device, dtype=torch.long)
        else:
            # Only the selected actions compete; original class ids stay intact.
            action_ids = choices
            active = {int(action_ids[0])}
        if 1 in active and self.blind is None:
            self.blind = blind_prompt(self.original, result.attentions)

        scores = raw.clone()
        plausible = raw >= raw.amax(-1, keepdim=True) + math.log(.1)
        alpha = None
        branch_probs = []
        for method in sorted(active - {0}):
            if method == 5:
                negatives = {}
                for name in ("high", "low"):
                    branch = decoder.forward(self.batch.get(name), self.suffix, self.states[name])
                    forwards += 1
                    negatives[name] = decoder.model.lm_head(branch.last_hidden_state[:, -1]).float()
                logp = raw.log_softmax(-1)
                high, low = negatives["high"], negatives["low"]
                method_scores = (raw + jsd_weight(logp, high) * (raw - high)
                                 + jsd_weight(logp, low) * (raw - low))
                entropy = -(logp.exp() * logp).sum(-1, keepdim=True)
                threshold = (-torch.expm1(-entropy)).clamp_min(1e-8)
                method_mask = raw >= raw.amax(-1, keepdim=True) + threshold.log()
                branch_probs = [high.softmax(-1)[0], low.softmax(-1)[0]]
            else:
                name = METHODS[method].lower()
                negative = self.blind if method == 1 else self.batch.get(name)
                branch = decoder.forward(negative, self.suffix, self.states[STATE_NAMES[method]])
                forwards += 1
                logits = decoder.model.lm_head(branch.last_hidden_state[:, -1]).float()
                alpha = math.expm1(.02 * (step + 1)) if method == 3 else 1.
                method_scores = raw + alpha * (raw - logits)
                method_mask = plausible
                branch_probs = [logits.softmax(-1)[0]]
            scores = torch.where(
                action_ids[:, None] == method,
                method_scores.masked_fill(~method_mask, -torch.inf),
                scores,
            )

        token = scores.argmax(-1)
        token_id = int(token[0])
        self.suffix = torch.cat((self.suffix, token[:, None]), dim=1)
        self.tokens.append(token_id)
        self.forwards += forwards
        action = int(action_ids[0])
        self.action_counts[METHODS[action]] += 1

        self.text, delta = _decode_delta(self.tokenizer, self.tokens, self.text)

        # Top-k rows: best final scores plus the raw argmax (for comparison
        # with the "No action" distribution) when it is not already there.
        ids = scores[0].argsort(descending=True)[: self.topk].tolist()
        ids = [int(i) for i in ids]
        raw_id = int(raw.argmax(-1)[0])
        if raw_id not in ids:
            ids.append(raw_id)
        original_probs = raw.softmax(-1)[0]
        cd_probs = scores.softmax(-1)[0]
        rows = []
        for index in ids:
            rows.append({
                "id": index,
                "text": self.tokenizer.decode([index]),
                "orig": _r4(original_probs[index]),
                "dist": [_r4(probs[index]) for probs in branch_probs],
                "cd": _r4(cd_probs[index]),
            })

        return {
            "type": "step",
            "t": step + 1,
            "token_id": token_id,
            "text": delta,
            "action": action,
            "action_name": METHODS[action],
            "router_probs": router_probs,
            "router_choice": router_choice,
            "allowed_actions": list(self.allowed_actions),
            "forced": forced,
            "forwards": forwards,
            "negatives": list(NEGATIVE_NAMES[action]),
            "alpha": _r4(alpha) if alpha is not None else None,
            "topk": rows,
            "ms": round((time.perf_counter() - start) * 1000, 4),
        }

    def done(self) -> dict:
        count = len(self.tokens)
        return {
            "type": "done",
            "caption": self.text.strip(),
            "tokens": count,
            "forwards_total": self.forwards,
            "forwards_fixed_cd": 2 * count,
            "elapsed_s": round(time.perf_counter() - self.started, 4),
            "action_counts": dict(self.action_counts),
        }


def stream_generate(batch, policy, *, eye=None, seed=DEFAULT_SEED,
                    max_tokens=DEFAULT_MAX_TOKENS, topk=DEFAULT_TOPK,
                    allowed_actions=None):
    """Yield one event dict per decoding step, then a final ``done`` event.

    ``policy`` is either ``"eye"`` (the router decides, as in the paper) or a
    forced method index ``0..5`` (legacy API). ``allowed_actions`` restricts
    routing to a nonempty subset and renormalizes its probabilities to one.

    ``seed`` only exists for signature compatibility with the offline engine:
    decoding here is always greedy (``scores.argmax``), so no generator is
    sampled and the seed cannot change the result.  It is still accepted
    because callers pass the same seed they used to build the batch (which
    matters for the VCD noise image).
    """
    max_tokens = int(max_tokens)
    topk = int(topk)
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    if topk < 1:
        raise ValueError("topk must be >= 1")
    runner = _Runner(batch, policy, eye, max_tokens, topk, allowed_actions)
    for step in range(max_tokens):
        event = runner.step(step)
        yield event
        if event["token_id"] in runner.decoder.eos:
            break
    yield runner.done()
