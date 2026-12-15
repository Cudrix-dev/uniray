"""Consumer conformance with the UniSim perception contract (#632).

UniRay runs through ``PerceptionStack``, the frozen reference consumer of UniSim, against
the frozen contract vectors: the reference producer without an engine, then every
MuJoCo-family engine whose runtime is installed. The same public code drives all of them, and
the vectors cover body order, the quaternion convention, static and dynamic rows, selected rows,
reset, rebuild, the device declaration, and close.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("warp", reason="warp-lang is required to create the UniRay caster")

import unisim  # noqa: E402
from unisim.backend.fake import FakeBackend  # noqa: E402
from unisim.conformance import assert_perception_stack_conformance  # noqa: E402
from unisim.perception import CONTRACT_QPOS, CONTRACT_SCENE_XML  # noqa: E402
from unisim.scene import SceneCfg  # noqa: E402

import uniray  # noqa: E402

COUNT = len(CONTRACT_QPOS)


def _caster(device: str):
    """Build UniRay's caster through the UniSim plugin factory."""

    def build(collision):
        return unisim.create_ray_caster(
            "uniray", num_envs=COUNT, num_rays=9, collision=collision, device=device
        )

    return build


def _host_state_callables(backend: FakeBackend):
    def set_qpos(contract: np.ndarray) -> None:
        backend._host_set_state(np.arange(COUNT), qpos=contract)

    def reset(env_ids: np.ndarray | None) -> None:
        rows = np.arange(COUNT) if env_ids is None else np.asarray(env_ids)
        backend._host_set_state(rows, qpos=np.zeros((rows.size, 2)))

    return set_qpos, reset


def _tensor_state_callables(backend, device: str):
    """Commit contract joint coordinates through the public tensor state path."""
    widths = backend.get_public_state_widths()
    columns = torch.as_tensor(
        np.asarray(backend.get_joint_state_qpos_indices(("slide", "yaw")), dtype=np.intp),
        device=device,
    )

    def commit(rows: np.ndarray, contract: np.ndarray | None) -> None:
        qpos = torch.zeros((rows.size, widths.nq), dtype=torch.float32, device=device)
        if contract is not None:
            qpos[:, columns] = torch.tensor(contract, dtype=torch.float32, device=device)
        qvel = torch.zeros((rows.size, widths.nv), dtype=torch.float32, device=device)
        env_ids = torch.as_tensor(rows, dtype=torch.int64, device=device)
        backend.set_state_tensor(env_ids, qpos, qvel)

    def set_qpos(contract: np.ndarray) -> None:
        commit(np.arange(COUNT), contract)

    def reset(env_ids: np.ndarray | None) -> None:
        commit(np.arange(COUNT) if env_ids is None else np.asarray(env_ids), None)

    return set_qpos, reset


def _write_contract_scene(tmp_path: Path) -> Path:
    model_path = tmp_path / "contract.xml"
    model_path.write_text(CONTRACT_SCENE_XML, encoding="utf-8")
    return model_path


def _require_cuda() -> str:
    if not torch.cuda.is_available():
        pytest.skip("the device-resident and CUDA packet slices need a CUDA device")
    return "cuda:0"


def test_plugin_declares_the_perception_contract_version() -> None:
    assert uniray.UNISIM_PERCEPTION_CONTRACT_VERSION == unisim.PERCEPTION_CONTRACT_VERSION


def test_reference_producer_on_cpu() -> None:
    backend = FakeBackend(num_envs=COUNT, num_actuators=2, perception=True)
    assert_perception_stack_conformance(
        backend, *_host_state_callables(backend), ray_caster=_caster("cpu"), device="cpu"
    )


def test_mujoco_host_bridge_packet_on_cuda(tmp_path: Path) -> None:
    """A HOST_BRIDGE pose block published on CUDA drives the same caster."""
    pytest.importorskip("mujoco")
    pytest.importorskip("mjbatch")
    from unisim import MuJoCoBackend

    device = _require_cuda()
    model_path = _write_contract_scene(tmp_path)
    backend = MuJoCoBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=COUNT,
        sim_dt=0.01,
        base_name="base",
        add_body_sensors=True,
    )
    try:
        backend.materialize()
        assert_perception_stack_conformance(
            backend,
            *_tensor_state_callables(backend, "cpu"),
            ray_caster=_caster(device),
            device=device,
        )
    finally:
        backend.close()


def test_mjwarp_device_resident_on_cuda(tmp_path: Path) -> None:
    """An ALIASED device-resident pose view drives the caster without a transfer."""
    pytest.importorskip("mujoco")
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("warp")
    import warp

    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("the MJWarp slice needs an active CUDA Warp device")
    device = "cuda:0"
    scene = SceneCfg(model_file=str(_write_contract_scene(tmp_path)))
    backend = unisim.create_backend(
        "mjwarp", scene, num_envs=COUNT, sim_dt=0.01, body_state_required=True
    )
    try:
        assert_perception_stack_conformance(
            backend,
            *_tensor_state_callables(backend, device),
            ray_caster=_caster(device),
            device=device,
        )
    finally:
        backend.close()


def test_motrix_ray_chain(tmp_path: Path) -> None:
    """The Motrix ray chain reads the compiled scene UniSim projects."""
    pytest.importorskip("motrixsim")
    from unisim import MotrixBackend

    device = _require_cuda()
    scene = SceneCfg(str(_write_contract_scene(tmp_path)))
    backend = MotrixBackend(scene, num_envs=COUNT, sim_dt=0.002)
    try:
        assert_perception_stack_conformance(
            backend,
            *_tensor_state_callables(backend, "cpu"),
            ray_caster=_caster(device),
            device=device,
        )
    finally:
        backend.close()
