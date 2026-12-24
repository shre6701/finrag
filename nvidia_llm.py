"""Send the notebook's prompts to a free model hosted by NVIDIA (build.nvidia.com) instead of Claude."""
import os
import re
import time

import requests

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"  # change with NVIDIA_MODEL in .env
GAP_SECONDS = 1.6  # the free tier allows about 40 calls a minute
_last_call = 0.0


def model_name() -> str:
    return os.environ.get("NVIDIA_MODEL", "").strip() or DEFAULT_MODEL


def call(user_prompt: str, system_prompt: str = None, max_tokens: int = 512, tries: int = 6) -> str:
    """Same arguments as the notebook's _call_claude."""
    global _last_call
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    body = {"model": model_name(), "messages": messages + [{"role": "user", "content": user_prompt}],
            "max_tokens": max_tokens + 1000, "temperature": 0}
    if "nemotron-3" in body["model"]:
        body["chat_template_kwargs"] = {"enable_thinking": False}  # faster, and enough for reading a filing
    problem = ""
    for attempt in range(tries):
        time.sleep(max(0.0, _last_call + GAP_SECONDS - time.monotonic()))
        _last_call = time.monotonic()
        try:
            r = requests.post(URL, json=body, timeout=180,
                              headers={"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}", "Accept": "application/json"})
        except (requests.ConnectionError, requests.Timeout) as e:
            problem = f"no connection ({type(e).__name__})"
        else:
            if r.status_code in (401, 403):
                raise SystemExit("NVIDIA rejected the key in .env. Make a new one at build.nvidia.com. It should start with nvapi-.")
            if r.status_code in (404, 410):
                raise SystemExit(f"NVIDIA no longer serves {body['model']}. Pick another chat model at build.nvidia.com/models "
                                 'and add NVIDIA_MODEL="its/name" to .env.')
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"].get("content") or ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                if text:
                    return text
                problem = "an empty answer"
            elif r.status_code == 429 or r.status_code >= 500:
                problem = f"NVIDIA is busy (code {r.status_code})"
            else:
                raise SystemExit(f"NVIDIA refused the request (code {r.status_code}): {r.text[:300]}")
        if attempt < tries - 1:
            wait = min(60, 5 * 2 ** attempt)
            print(f"    {problem}, trying again in {wait}s")
            time.sleep(wait)
    raise SystemExit(f"Stopped: {problem}. Finished answers are saved. Run the same command later to carry on.")
