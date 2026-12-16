"""Run with python -m benchmarks.bench_hip on a ROCm device."""

import argparse
import json
import os
import time

import numpy as np
import torch
from benchmarks.bench_metal import _mesh_collision, _primitive_collision, _rays
from unisim.perception.ray_query import PoseTensorView

import uniray


def run(collision, envs, rays, iterations):
    caster = uniray.create_ray_caster(
        envs, rays, collision=collision, backend="hip", device="cuda:0"
    )
    try:
        caster.materialize(collision.scene)
        names = collision.scene.body_names
        caster.bind_pose_layout(names)
        packet = np.zeros((envs, 1, 7), dtype=np.float32)
        packet[..., 3] = 1
        poses = []
        for offset in (0.0, 0.1):
            packet[:, 0, 2] = offset
            data = torch.tensor(packet, device="cuda:0")
            poses.append(PoseTensorView(names, data[..., :3], data[..., 3:]))
        caster.update_pose_tensor(poses[0])
        origins, directions = _rays(rays, "cuda:0")
        for dynamic in (False, True):
            times = []
            events = []
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for i in range(iterations + 10):
                t = time.perf_counter()
                start.record()
                if dynamic:
                    caster.update_pose_tensor(poses[i % 2])
                result = caster.trace_tensor(origins, directions, 10.0, min_distance=0.1)
                end.record()
                end.synchronize()
                elapsed = (time.perf_counter() - t) * 1000
                if i >= 10:
                    times.append(elapsed)
                    events.append(start.elapsed_time(end))
            distances = result.distance.cpu().numpy()
            assert np.isfinite(distances).all() and result.hit.cpu().numpy().any()
            print(
                json.dumps(
                    dict(
                        scene="mesh" if collision.meshes else "primitives",
                        envs=envs,
                        rays=rays,
                        update=dynamic,
                        iterations=iterations,
                        mean_ms=np.mean(times),
                        p50_ms=np.median(times),
                        p95_ms=np.percentile(times, 95),
                        event_ms=np.mean(events),
                        Mrays_s=envs * rays / np.mean(times) / 1000,
                    )
                ),
                flush=True,
            )
    finally:
        caster.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", nargs="+", type=int, default=[64, 256, 1024, 4096])
    parser.add_argument("--rays", type=int, default=512)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    print(
        json.dumps(
            dict(
                device=props.name,
                arch=props.gcnArchName,
                torch=torch.__version__,
                hip=torch.version.hip,
                override=os.getenv("HSA_OVERRIDE_GFX_VERSION"),
            )
        )
    )
    for scene in (_primitive_collision(), _mesh_collision()):
        for count in args.envs:
            run(scene, count, args.rays, args.iters)
