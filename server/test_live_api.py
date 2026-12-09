"""Real CPU model + FastAPI streaming check with an in-memory uploaded image.

Run: python test_live_api.py (no browser or persistent listening server).
"""
import io
import json

from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

import server


def main():
    server.bootstrap(server.CONFIG["octopus_root"])
    server._load_model()
    assert server.STATUS["state"] == "ready", server.STATUS
    # No context manager: model was loaded synchronously, no lifespan thread.
    client = TestClient(server.app)
    try:
        picture = Image.new("RGB", (384, 384), (30, 70, 110))
        ImageDraw.Draw(picture).ellipse((80, 70, 300, 290), fill=(240, 180, 60))
        payload = io.BytesIO()
        picture.save(payload, "PNG")
        for subset in ([0, 2, 4], [1, 3, 5], [5]):
            response = client.post("/api/generate", data={
                "policy": "eye", "max_tokens": "6",
                "allowed_actions": json.dumps(subset),
            }, files={"image": ("test.png", payload.getvalue(), "image/png")})
            assert response.status_code == 200, response.text
            events = [json.loads(line) for line in response.text.splitlines()]
            assert events[0]["type"] == "start"
            assert events[0]["allowed_actions"] == subset
            assert events[-1]["type"] == "done", events[-1]
            steps = events[1:-1]
            for step in steps:
                assert step["type"] == "step", step
                assert step["action"] in subset
                assert step["action"] == step["router_choice"]
                assert abs(sum(step["router_probs"]) - 1) < 1e-12
                assert all(step["router_probs"][index] == 0
                           for index in range(6) if index not in subset)
            assert not server.GEN_LOCK.locked()
            print(f"uploaded image, subset={subset}, "
                  f"actions={[step['action_name'] for step in steps]}, "
                  f"caption={events[-1]['caption']!r}", flush=True)
        print("OK: real CPU upload API streams honor all three selected subsets", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
