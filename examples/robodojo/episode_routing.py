import re
import time
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

import requests


ROUTER = "http://127.0.0.1:21851"


@dataclass(frozen=True)
class EpisodeRoute:
    slot: int
    engine_index: int
    worker_id: str
    endpoint: str
    weight_version: str

    def attest(self, meta):
        if str(meta.get("weight_version")) != self.weight_version:
            raise ValueError("Pinned engine returned a different or missing policy version")

    def record(self):
        return {"scheme": "eight-slot-mod-four-v1", **asdict(self)}


def select_route(router_endpoint, slot, model, get_json):
    if router_endpoint != ROUTER + "/generate" or type(slot) is not int or not 0 <= slot < 8:
        raise ValueError("Expected the private eight-card router and a managed slot 0..7")
    workers = get_json(ROUTER + "/workers")["workers"]
    if len(workers) != 4:
        raise ValueError("Expected four registered TP2 engines")
    for worker in workers:
        if not (worker["is_healthy"] is True and worker["worker_type"] == "regular" and worker["model_id"] == model and str(worker["metadata"]["tp_size"]) == "2" and worker["id"] and re.fullmatch(r"http://192\.0\.2\.41:[1-9][0-9]{0,4}", worker["url"])):
            raise ValueError("Unhealthy, unexpected, or non-local engine in the training registry")
    if len({worker["url"] for worker in workers}) != 4 or len({worker["id"] for worker in workers}) != 4:
        raise ValueError("Duplicate engine identity in the training registry")
    ordered = sorted(workers, key=lambda worker: urlsplit(worker["url"]).port)
    versions = set()
    for worker in ordered:
        info = get_json(worker["url"] + "/model_info")
        version = str(info.get("weight_version"))
        if info["model_path"] != model or not re.fullmatch(r"[0-9]+", version):
            raise ValueError("Engine has not loaded a synchronized native training policy")
        versions.add(version)
    if len(versions) != 1:
        raise ValueError("Training engines disagree on the policy version")
    index = slot % len(ordered)
    chosen = ordered[index]
    return EpisodeRoute(slot, index, chosen["id"], chosen["url"] + "/generate", versions.pop())


def pin_episode(client, router_endpoint, slot, model):
    def get_json(url):
        response = client.get(url, timeout=4, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError(f"Engine discovery HTTP {response.status_code} from {url}")
        return response.json()

    for attempt in range(3):
        try:
            return select_route(router_endpoint, slot, model, get_json)
        except (ValueError, KeyError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(1)
