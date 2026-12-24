"""Send the notebook's prompts to a free model hosted by NVIDIA (build.nvidia.com) instead of Claude."""
import os
import re
import time

import requests

URL = "https://integrate.api.nvidia.com/v1/chat/completions"
# Tried in this order. NVIDIA lists models that some accounts can't call (error 404), so one name is not enough.
MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "z-ai/glm-5.3-flash",
    "minimaxai/minimax-m3.1-flash",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "moonshotai/kimi-k3.1-pro",
    "stepfun-ai/step-5-preview",
]
GAP_SECONDS = 1.6  # the free tier allows about 40 calls a minute
_last_call = 0.0


class ModelUnavailable(Exception):
    """This account can't use this model."""


def model_name() -> str:
    return os.environ.get("NVIDIA_MODEL", "").strip() or MODELS[0]


def pick_model(first: str = "") -> str:
    """Use NVIDIA_MODEL if set. Otherwise the first model that answers, starting with `first`."""
    chosen = os.environ.get("NVIDIA_MODEL", "").strip()
    for name in [chosen] if chosen else list(dict.fromkeys(([first] if first else []) + MODELS)):
        os.environ["NVIDIA_MODEL"] = name
        try:
            call("Reply with one word: ready", max_tokens=5, tries=2, testing=True)
            return name
        except ModelUnavailable as e:
            print(f"  {name}: {e}. Trying the next one." if not chosen else f"  {name}: {e}.")
    raise SystemExit("None of the models worked for this account. Open a chat model marked Free Endpoint at build.nvidia.com/models, "
                     'copy the model name from its code sample, and add NVIDIA_MODEL="that/name" to .env.')


def call(user_prompt: str, system_prompt: str = None, max_tokens: int = 512, tries: int = 6,
         testing: bool = False) -> str:
    """Same arguments as the notebook's _call_claude."""
    global _last_call
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    body = {"model": model_name(), "messages": messages + [{"role": "user", "content": user_prompt}],
            "max_tokens": max_tokens + 1000, "temperature": 0}
    if "nemotron-3" in body["model"]:
        body["chat_template_kwargs"] = {"enable_thinking": False}  # faster, and enough for reading a filing
    else:
        body["max_tokens"] += 7000  # other models may think first, and thinking counts towards the limit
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
                if testing:
                    raise ModelUnavailable(f"not available to this account (code {r.status_code})")
                raise SystemExit(f"NVIDIA stopped serving {body['model']} to this account partway through. "
                                 "Finished answers are saved. Run the same command later to carry on.")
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
    if testing:
        raise ModelUnavailable(problem)
    raise SystemExit(f"Stopped: {problem}. Finished answers are saved. Run the same command later to carry on.")
