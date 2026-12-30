"""Minimal OpenAI chat client. Set OPENAI_API_KEY; it is only needed for calls that are not in the cached answers."""
from __future__ import annotations
import os, time
import httpx


def _req(path, body=None, timeout=90):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set (needed because this answer is not in the cached files)")
    for attempt in range(4):
        try:
            r = httpx.request("POST" if body is not None else "GET", "https://api.openai.com/v1" + path, json=body,
                              headers={"Authorization": "Bearer " + key, "Accept-Encoding": "identity"}, timeout=timeout)
        except httpx.HTTPError:
            time.sleep(1 + attempt); continue
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
        return r.json(), dict(r.headers)
    raise RuntimeError("HTTP 599: connection failed repeatedly")


def models() -> list[str]:
    return sorted(m["id"] for m in _req("/models")[0]["data"])


def chat(model, system, user, *, json_mode=True, retries=4, **kw) -> dict:
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **kw}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    for a in range(retries):
        try:
            t = time.time()
            d, h = _req("/chat/completions", body)
            return {"text": d["choices"][0]["message"]["content"], "usage": d.get("usage", {}),
                    "model": d.get("model"), "latency": time.time() - t,
                    "fingerprint": d.get("system_fingerprint")}
        except RuntimeError as e:
            if "HTTP 429" in str(e) or "HTTP 5" in str(e):
                time.sleep(2 ** a * 2); continue
            raise
    raise RuntimeError("retries exhausted")
