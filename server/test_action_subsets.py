"""Fast CPU tests for restricted routing and the multipart API (no model load).

Run: python -m unittest test_action_subsets -v
"""
from __future__ import annotations

import io
import itertools
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import live_engine
import server


class Tokenizer:
    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


class FakeDecoder:
    device = torch.device("cpu")
    eos = (-1,)
    processor = SimpleNamespace(tokenizer=Tokenizer())
    model = SimpleNamespace(lm_head=lambda hidden: hidden)

    def __init__(self):
        self.calls = []

    def batch(self, *args):
        return FakeBatch(self)

    def forward(self, prompt, suffix, state, attention=False):
        self.calls.append((prompt.name, attention))
        hidden = torch.tensor([[[2., 1., 0., -1., -2., -3.]]])
        return SimpleNamespace(last_hidden_state=hidden, attentions=())


class FakeBatch:
    def __init__(self, decoder):
        self.decoder = decoder

    def get(self, name):
        return SimpleNamespace(name=name, mask=torch.ones((1, 2), dtype=torch.long))


class FakeEye:
    def __call__(self, hidden):
        # Global winner MFCD is excluded in several tests.
        return torch.tensor([[3., 2., 4., 1., 5., 10.]])


class SubsetTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(live_engine.normalise_allowed_actions(), tuple(range(6)))
        self.assertEqual(live_engine.normalise_allowed_actions([4, 0, 4]), (0, 4))
        for bad in ([], "0,2", {}, [True], [False], [6], [-1], [2.0], ["2"], [None]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                live_engine.normalise_allowed_actions(bad)

    def test_all_63_nonempty_subsets(self):
        generator = torch.Generator().manual_seed(1208)
        logits = torch.randn((128, 6), generator=generator)
        # Extremely small raw masses must still normalize after restriction.
        logits[0] = torch.tensor([-10000., -10001., -10002., -10003., -10004., 10000.])
        logits[1].zero_()  # deterministic tie-breaking uses original class order
        for size in range(1, 7):
            for subset in itertools.combinations(range(6), size):
                with self.subTest(subset=subset):
                    probs, choices = live_engine.router_distribution(logits, subset)
                    self.assertTrue(torch.isfinite(probs).all())
                    torch.testing.assert_close(probs.sum(-1), torch.ones(128, dtype=torch.double),
                                               atol=1e-12, rtol=0)
                    excluded = sorted(set(range(6)) - set(subset))
                    self.assertTrue((probs[:, excluded] == 0).all())
                    expected = torch.tensor(subset)[logits[:, list(subset)].argmax(-1)]
                    self.assertTrue(torch.equal(choices, expected))
                    torch.testing.assert_close(probs[:, list(subset)],
                                               logits[:, list(subset)].double().softmax(-1))
                    # Serialization must not round away the normalization.
                    row = json.loads(json.dumps(probs[0].tolist()))
                    self.assertAlmostEqual(sum(row), 1, places=12)

    def test_all_subsets_execute_only_selected_actions(self):
        for size in range(1, 7):
            for subset in itertools.combinations(range(6), size):
                decoder = FakeDecoder()
                with self.subTest(subset=subset), patch.object(
                    live_engine, "blind_prompt", return_value=SimpleNamespace(name="blind")
                ):
                    events = list(live_engine.stream_generate(
                        FakeBatch(decoder), "eye", eye=FakeEye(), max_tokens=2,
                        allowed_actions=list(subset)))
                for step in events[:-1]:
                    self.assertIn(step["action"], subset)
                    self.assertEqual(step["action"], step["router_choice"])
                    self.assertEqual(step["allowed_actions"], list(subset))
                    self.assertAlmostEqual(sum(step["router_probs"]), 1, places=12)
                    self.assertEqual(step["forwards"], 1 if step["action"] == 0
                                     else 3 if step["action"] == 5 else 2)
                    for index in set(range(6)) - set(subset):
                        self.assertEqual(step["router_probs"][index], 0)
                if 1 not in subset:
                    self.assertFalse(any(attention for _, attention in decoder.calls))

    def test_global_winner_is_not_executed_when_excluded(self):
        decoder = FakeDecoder()
        events = list(live_engine.stream_generate(FakeBatch(decoder), "eye", eye=FakeEye(),
                                                 max_tokens=2, allowed_actions=[0, 2, 4]))
        self.assertTrue(all(step["action"] == 4 for step in events[:-1]))
        self.assertEqual([name for name, _ in decoder.calls], ["original", "icd"] * 2)

    def test_fixed_policy_cannot_bypass_subset(self):
        with self.assertRaises(ValueError):
            list(live_engine.stream_generate(FakeBatch(FakeDecoder()), 5,
                                             eye=FakeEye(), allowed_actions=[0, 2, 4]))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.decoder = FakeDecoder()
        self.patches = [
            patch.object(server, "LIVE", live_engine),
            patch.object(server, "DECODER", self.decoder),
            patch.object(server, "EYE", FakeEye()),
            patch.object(server, "STATUS", {"state": "ready", "device": "cpu", "error": None}),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        # Not entering its context manager avoids model-loading lifespan.
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)
        picture = io.BytesIO()
        Image.new("RGB", (16, 16), "red").save(picture, "PNG")
        self.image = picture.getvalue()

    def generate(self, actions, **extra):
        return self.client.post("/api/generate", data={
            "policy": "eye", "allowed_actions": actions, "max_tokens": "2", **extra
        }, files={"image": ("test.png", self.image, "image/png")})

    def test_api_stream_carries_subset(self):
        response = self.generate("[0,2,4]")
        self.assertEqual(response.status_code, 200, response.text)
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(events[0]["allowed_actions"], [0, 2, 4])
        self.assertEqual(events[-1]["type"], "done")
        for step in events[1:-1]:
            self.assertEqual(step["action"], 4)
            self.assertAlmostEqual(sum(step["router_probs"]), 1, places=12)
        self.assertFalse(server.GEN_LOCK.locked())

    def test_invalid_subsets_return_400_and_release_lock(self):
        for bad in ("[]", "null", "true", "0", "{}", "[true]", "[2.0]", "[6]", "[\"2\"]", "not json"):
            with self.subTest(bad=bad):
                response = self.generate(bad)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertFalse(server.GEN_LOCK.locked())
        response = self.generate("[0,2,4]", policy="5")
        self.assertEqual(response.status_code, 400)
        self.assertFalse(server.GEN_LOCK.locked())

    def test_omitted_subset_remains_backward_compatible(self):
        response = self.client.post("/api/generate", data={"max_tokens": "1"},
                                    files={"image": ("test.png", self.image, "image/png")})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(events[0]["allowed_actions"], list(range(6)))
        self.assertEqual(events[1]["action"], 5)
        self.assertFalse(server.GEN_LOCK.locked())

    def test_index_is_live_only(self):
        response = self.client.get("/index.html")
        self.assertEqual(response.status_code, 200)
        self.assertIn('location.replace("live.html"', response.text)
        self.assertNotIn("app.js", response.text)
        self.assertNotIn("scenarios.js", response.text)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
