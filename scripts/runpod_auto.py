#!/usr/bin/env python
"""Drive RunPod from your PC (Phase 4) through its GraphQL API.

Needs RUNPOD_API_KEY, plus HF_TOKEN / KAGGLE_API_TOKEN / KAGGLE_USERNAME (passed to the pod). Keys are never printed.

  python scripts/runpod_auto.py price                 balance + live H100 prices
  python scripts/runpod_auto.py launch [--secure]     create the pod; it runs scripts/runpod_run.sh unattended
  python scripts/runpod_auto.py status                our pods, uptime, cost so far
  python scripts/runpod_auto.py watch                 poll until the pod is gone; terminate it if it runs past MAX_POD_USD
  python scripts/runpod_auto.py terminate             terminate every pod named purelands
"""
import json
import os
import sys
import time
import urllib.request

API = "https://api.runpod.io/graphql"
GPU = os.environ.get("POD_GPU", "NVIDIA H100 80GB HBM3")    # e.g. POD_GPU="NVIDIA H200"
IMAGE = "runpod/pytorch:2.2.0-cu1290-torch2130-ubuntu2404"
NAME = "purelands"
CODE_REPO = "ahsan1339/purelands-code"
TRAIN_BUDGET_USD = 8.0
MAX_POD_USD = float(os.environ.get("MAX_POD_USD", 8.95))   # whole pod incl. image pull; balance was ~$9.07


def gql(query, variables=None):
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        sys.exit("RUNPOD_API_KEY is not set")
    req = urllib.request.Request(API, data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                                          "User-Agent": "purelands-runpod-auto"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    if out.get("errors"):
        raise RuntimeError(json.dumps(out["errors"])[:800])
    return out["data"]


def price():
    d = gql("""query { myself { clientBalance currentSpendPerHr }
      gpuTypes(input: {id: "%s"}) { id memoryInGb securePrice communityPrice
        lowestPrice(input: {gpuCount: 1}) { minimumBidPrice uninterruptablePrice stockStatus } } }""" % GPU)
    me, g = d["myself"], d["gpuTypes"][0]
    print(f"balance ${me['clientBalance']:.2f}, current spend ${me['currentSpendPerHr'] or 0:.2f}/h")
    print(f"{g['id']}: community ${g['communityPrice']}/h, secure ${g['securePrice']}/h, "
          f"stock {g['lowestPrice']['stockStatus']}")
    return me, g


def pods():
    return [p for p in gql("""query { myself { pods { id name desiredStatus costPerHr
        runtime { uptimeInSeconds } } } }""")["myself"]["pods"] if p["name"] == NAME]


def launch(secure=False):
    if pods():
        sys.exit("a purelands pod already exists - not launching a second one")
    me, g = price()
    p = g["securePrice"] if secure else g["communityPrice"]
    if me["clientBalance"] < MAX_POD_USD:
        print(f"WARNING: balance ${me['clientBalance']:.2f} is below the pod cap ${MAX_POD_USD}")
    env = {k: os.environ[k] for k in ("HF_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME")}
    env.update(PRICE_PER_HOUR=str(p), MAX_POD_USD=str(min(MAX_POD_USD, me["clientBalance"] - 0.1)),
               TRAIN_BUDGET_USD=str(TRAIN_BUDGET_USD), HF_HUB_DISABLE_PROGRESS_BARS="1")
    start = ("bash -c 'pip install -q -U huggingface_hub && "
             f"hf download {CODE_REPO} --local-dir /workspace/purelands --quiet && "
             f"bash /workspace/purelands/scripts/{os.environ.get('POD_SCRIPT', 'runpod_run.sh')}'")
    inp = {"cloudType": "SECURE" if secure else "COMMUNITY", "gpuCount": 1, "gpuTypeId": GPU, "name": NAME,
           "imageName": IMAGE, "dockerArgs": start, "containerDiskInGb": 60, "volumeInGb": 0,
           "allowedCudaVersions": ["12.9", "13.0", "13.1", "13.2"],     # the image is built for CUDA 12.9
           "minVcpuCount": int(os.environ.get("POD_MIN_VCPU", 4)),
           "minMemoryInGb": int(os.environ.get("POD_MIN_RAM_GB", 16)), "ports": "22/tcp", "volumeMountPath": "/workspace",
           "env": [{"key": k, "value": v} for k, v in env.items()]}
    d = gql("""mutation($input: PodFindAndDeployOnDemandInput) {
        podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }""", {"input": inp})
    pod = d["podFindAndDeployOnDemand"]
    print(f"LAUNCHED pod {pod['id']} at ${pod['costPerHr']}/h")


def status():
    ps = pods()
    if not ps:
        print("no purelands pod")
    for p in ps:
        up = (p.get("runtime") or {}).get("uptimeInSeconds") or 0
        print(f"pod {p['id']}: {p['desiredStatus']}, up {up / 3600:.2f} h, ~${up / 3600 * p['costPerHr']:.2f} so far")
    return ps


def terminate():
    for p in pods():
        gql('mutation { podTerminate(input: {podId: "%s"}) }' % p["id"])
        print(f"terminated pod {p['id']}")


def watch(poll_s=300):
    seen = False
    while True:
        try:
            ps = status()
        except Exception as e:          # network blips shouldn't kill the watcher
            print("status failed:", e, flush=True); time.sleep(poll_s); continue
        if not ps:
            print("pod is gone - done" if seen else "no pod to watch"); return
        seen = True
        p = ps[0]
        up = ((p.get("runtime") or {}).get("uptimeInSeconds") or 0) / 3600
        if up * p["costPerHr"] > MAX_POD_USD + 0.05 or p["desiredStatus"] == "EXITED":
            print("over the cap or exited -> terminating", flush=True)
            terminate(); return
        sys.stdout.flush(); time.sleep(poll_s)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "price":
        price()
    elif cmd == "launch":
        launch("--secure" in sys.argv)
    elif cmd == "launch-wait":          # retry every 3 min until stock appears, then watch the pod
        hours = float(sys.argv[2]) if len(sys.argv) > 2 else 6
        deadline = time.time() + hours * 3600
        while True:
            try:
                launch("--secure" in sys.argv)
                break
            except RuntimeError as e:
                if "SUPPLY_CONSTRAINT" not in str(e) or time.time() > deadline:
                    raise
                print(time.strftime("%H:%M"), "no stock yet, retrying in 3 min", flush=True)
                time.sleep(180)
        watch()
    elif cmd == "status":
        status()
    elif cmd == "watch":
        watch()
    elif cmd == "terminate":
        terminate()
    else:
        sys.exit(__doc__)
