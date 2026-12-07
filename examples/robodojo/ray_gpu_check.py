import ctypes
import json
import os
from pathlib import Path
import ray


@ray.remote(num_gpus=1)
class VerifyDevice:
    def report(self):
        driver = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        output = ctypes.create_string_buffer(64)
        assert driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == 1
        assert driver.cuDeviceGetPCIBusId(output, 64, 0) == 0
        return {"assignment": ray.get_runtime_context().get_accelerator_ids()["GPU"], "mask": os.environ["CUDA_VISIBLE_DEVICES"], "bus": output.value.decode().lower()}


ray.init(address=os.environ["RAY_ADDRESS"], log_to_driver=False)
full = os.environ.get("RD_PHASE") == "eight-card"
count = 8 if full else 2
assert ray.cluster_resources()["GPU"] == count
actors = [VerifyDevice.remote() for _ in range(count)]
try:
    devices = ray.get([actor.report.remote() for actor in actors], timeout=120)
    inventory = (Path(os.environ["RD_RUN"]) / "native-train/device-inventory.csv").read_text().splitlines()
    expected = {line.split(", ")[2].lower().replace("00000000:", "0000:") for line in inventory if full or line.split(", ")[0] in ("6", "7")}
    assert {entry["bus"] for entry in devices} == expected, devices
    print("VERIFIED_RAY_GPUS", json.dumps(devices), flush=True)
finally:
    for actor in actors:
        ray.kill(actor)
    ray.shutdown()
