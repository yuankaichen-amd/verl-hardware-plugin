# Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the aqueduct checkpoint engine, driven the way CheckpointEngineManager drives it.

No GPU, JAX or vLLM: a fake `jax` module plays each trainer worker's JAX process in turn, and a fake sender
configures the replicas' handed-off copies as Aqueduct's sender does on JAX process 0. What is under test is the
engine's wiring: which side a worker is on, which replica's config each rollout worker gets, what reaches the sender,
and the request each rollout worker hands verl's vLLM adapter.
"""

import asyncio
import sys
import types

import pytest

pytest.importorskip("rocm_aqueduct")

# verl.checkpoint_engine.base imports verl's rollout utilities, which import uvicorn and fastapi; the CPU CI does not
# install them and nothing here uses them
for _mod_name in ("uvicorn", "fastapi"):
    if _mod_name not in sys.modules:
        try:
            __import__(_mod_name)
        except ImportError:
            _stub = types.ModuleType(_mod_name)
            _stub.FastAPI = object  # type: ignore[attr-defined]
            _stub.Server = object  # type: ignore[attr-defined]
            _stub.Config = object  # type: ignore[attr-defined]
            sys.modules[_mod_name] = _stub

from verl.checkpoint_engine.base import CheckpointEngineRegistry  # noqa: E402
from verl_hardware_plugin.accelerators.rocm.engines import aqueduct_checkpoint_engine as aq  # noqa: E402

TRAINERS, TP, REPLICAS = 4, 4, 2
KWARGS = {"model": "qwen3-30b-a3b", "rollout_tp": TP, "replicas": REPLICAS}


class _FakeJax(types.ModuleType):
    """The JAX a trainer worker sees: process `index` of a distributed job over `count` devices."""

    def __init__(self):
        super().__init__("jax")
        self.index, self.count, self.initialized = 0, TRAINERS, True
        self.distributed = types.SimpleNamespace(is_initialized=lambda: self.initialized)

    def process_index(self):
        return self.index

    def device_count(self):
        return self.count


class _FakeSender:
    """Aqueduct's sender as far as the engine sees it: JAX process 0 configures every copy, at construction under
    pairs and in `configure` under direct and m2n."""

    built: list = []

    def __init__(self, fleet, model, rendezvous_dir, *, dtype, layout, one_comm):
        self.fleet, self.options, self.sent, self.configured = fleet, (model, dtype, layout, one_comm), [], []
        if layout == "pairs":
            self._configure_copies("COMM_UID")
        _FakeSender.built.append(self)

    def _configure_copies(self, id_key):
        if sys.modules["jax"].process_index() == 0:
            for copy in self.fleet.sessions:
                copy.create_transport(
                    {
                        "BACKEND": "amd",
                        "MODEL": self.options[0],
                        id_key: f"{copy.index:02x}" * 128,
                        "TRAINERS": self.fleet.jax_tp,
                    }
                )

    def configure(self, params):
        self.configured.append(params)
        self._configure_copies("M2N_UID" if self.options[2] == "m2n" else "COMM_UID")

    def update_weights(self, params):
        self.sent.append(params)


@pytest.fixture
def jax(monkeypatch):
    fake = _FakeJax()
    monkeypatch.setitem(sys.modules, "jax", fake)
    monkeypatch.setattr(aq, "AqueductTransferEngine", _FakeSender)
    _FakeSender.built = []
    return fake


def _engine(**overrides):
    return aq.AqueductCheckpointEngine(bucket_size=1 << 20, **{**KWARGS, **overrides})


def _prepare_all(jax, **overrides):
    """Prepare every trainer worker, then every rollout worker, as the manager does; return engines and metadata."""
    trainers, rollouts, metadata = [], [], []
    for index in range(TRAINERS):
        jax.index, jax.initialized = index, True
        trainers.append(_engine(**overrides))
        metadata.append(trainers[-1].prepare())
    jax.initialized = False
    for _ in range(REPLICAS * TP):
        rollouts.append(_engine(**overrides))
        metadata.append(rollouts[-1].prepare())
    return trainers, rollouts, metadata


def _init_all(trainers, rollouts, metadata):
    actor_kwargs, rollout_kwargs = aq.AqueductCheckpointEngine.build_topology(len(trainers), len(rollouts), metadata)
    for i, engine in enumerate(trainers):
        engine.init_process_group(**{k: v[i] for k, v in actor_kwargs.items()})
    for i, engine in enumerate(rollouts):
        engine.init_process_group(**{k: v[i] for k, v in rollout_kwargs.items()})


def test_registered():
    assert CheckpointEngineRegistry.get("aqueduct") is aq.AqueductCheckpointEngine
    assert aq.AqueductCheckpointEngine.consumes_training_engine
    assert aq.AqueductCheckpointEngine.wire_format == "weight_transfer"
    assert aq.AqueductCheckpointEngine.needs_kv_cache_released is False


def test_each_rollout_worker_gets_its_replicas_config(jax):
    trainers, rollouts, metadata = _prepare_all(jax)
    _init_all(trainers, rollouts, metadata)

    requests = [asyncio.run(engine.receive_weights(global_steps=1)) for engine in rollouts]
    uids = [request["init_info"]["config"]["COMM_UID"][:2] for request in requests]
    assert uids == ["00"] * TP + ["01"] * TP  # replica by replica, rank by rank
    assert all(request["update_info"] == {} for request in requests)
    first = _FakeSender.built[0]
    assert first.fleet.jax_tp == TRAINERS and first.fleet.vllm_tp == TP and len(first.fleet.sessions) == REPLICAS
    assert first.options == ("qwen3-30b-a3b", "bfloat16", "pairs", True)


def test_only_jax_process_zero_reports_the_configs(jax):
    _, _, metadata = _prepare_all(jax)
    assert [m["configs"] is not None for m in metadata[:TRAINERS]] == [True] + [False] * (TRAINERS - 1)
    assert [m["side"] for m in metadata[TRAINERS:]] == ["rollout"] * (REPLICAS * TP)


def test_the_sender_is_built_once_and_sends_the_live_arrays(jax):
    engine = _engine()
    engine.prepare()
    engine.prepare()  # the manager prepares before every sync
    assert len(_FakeSender.built) == 1

    session = types.SimpleNamespace(
        mesh="the actor's mesh",
        stacked_weights=lambda: {"token_embedder": {"embedding": 1}, "decoder": {"decoder_norm": {"scale": 2}}},
    )
    asyncio.run(engine.send_weights(types.SimpleNamespace(session=session), global_steps=3))
    (sent,) = _FakeSender.built[0].sent
    assert sent == {"base.token_embedder.embedding": 1, "base.decoder.decoder_norm.scale": 2}
    assert _FakeSender.built[0].fleet.mesh == "the actor's mesh"


def test_rollout_workers_that_do_not_fill_the_replicas_are_refused(jax):
    trainers, rollouts, metadata = _prepare_all(jax)
    with pytest.raises(ValueError, match="not 2 replicas x tp=4"):
        aq.AqueductCheckpointEngine.build_topology(len(trainers), len(rollouts) - 1, metadata[:-1])


def test_a_trainer_worker_without_jax_is_refused(jax):
    trainers, rollouts, metadata = _prepare_all(jax)
    metadata[0] = {"side": "rollout"}
    with pytest.raises(RuntimeError, match="must be a MaxText trainer's"):
        aq.AqueductCheckpointEngine.build_topology(len(trainers), len(rollouts), metadata)


def test_a_rollout_worker_without_a_config_refuses_to_receive(jax):
    jax.initialized = False
    engine = _engine()
    engine.prepare()
    with pytest.raises(RuntimeError, match="no replica config"):
        asyncio.run(engine.receive_weights())


def test_send_before_prepare_is_refused(jax):
    with pytest.raises(RuntimeError, match="prepare must run"):
        asyncio.run(_engine().send_weights(types.SimpleNamespace(session=None)))


def _patch_training_session(monkeypatch, session):
    from verl_hardware_plugin.accelerators.rocm.primus.maxtext import engine as maxtext_engine

    monkeypatch.setattr(maxtext_engine, "training_session", lambda: session)


@pytest.mark.parametrize(
    "layout,id_key,one_comm", [("direct", "COMM_UID", True), ("rail", "COMM_UID", True), ("m2n", "M2N_UID", False)]
)
def test_a_sender_that_reads_the_training_split_configures_the_replicas_before_the_first_send(
    jax, monkeypatch, layout, id_key, one_comm
):
    session = types.SimpleNamespace(mesh="the actor's mesh", stacked_weights=lambda: {"decoder": {"w": 1}})
    _patch_training_session(monkeypatch, session)
    trainers, rollouts, metadata = _prepare_all(jax, layout=layout)

    first = _FakeSender.built[0]
    assert first.options == ("qwen3-30b-a3b", "bfloat16", layout, one_comm)
    assert first.configured == [{"base.decoder.w": 1}] and first.fleet.mesh == "the actor's mesh"
    _init_all(trainers, rollouts, metadata)
    requests = [asyncio.run(engine.receive_weights(global_steps=1)) for engine in rollouts]
    assert [request["init_info"]["config"][id_key][:2] for request in requests] == ["00"] * TP + ["01"] * TP


@pytest.mark.parametrize("layout", ["direct", "rail", "m2n"])
def test_a_layout_that_reads_the_training_split_needs_a_training_session(jax, monkeypatch, layout):
    _patch_training_session(monkeypatch, None)
    with pytest.raises(RuntimeError, match=f"the {layout} layout needs this process's MaxText training session"):
        _engine(layout=layout).prepare()


def _replicas_on_two_nodes(jax, monkeypatch, layout):
    """Every engine prepared, the last rollout worker moved to another node."""
    _patch_training_session(monkeypatch, types.SimpleNamespace(mesh="m", stacked_weights=lambda: {}))
    trainers, rollouts, metadata = _prepare_all(jax, layout=layout)
    metadata[-1] = {**metadata[-1], "host": "another-node"}
    return len(trainers), len(rollouts), metadata


def test_rail_needs_every_replica_on_one_node(jax, monkeypatch):
    with pytest.raises(ValueError, match="every replica must sit on one node"):
        aq.AqueductCheckpointEngine.build_topology(*_replicas_on_two_nodes(jax, monkeypatch, "rail"))


def test_the_other_layouts_take_replicas_on_several_nodes(jax, monkeypatch):
    aq.AqueductCheckpointEngine.build_topology(*_replicas_on_two_nodes(jax, monkeypatch, "direct"))


def test_an_unknown_layout_is_refused():
    with pytest.raises(ValueError, match="'pairs', 'direct', 'rail' or 'm2n'"):
        _engine(layout="blocks")
