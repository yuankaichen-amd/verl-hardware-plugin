# Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Aqueduct checkpoint engine: MaxText (JAX) trainer to vLLM, each trainer GPU's own shard, no gather.

Aqueduct (`rocm_aqueduct`) plans the transfer from the model's shapes alone: every trainer GPU sends each vLLM rank
the part of the weights that rank holds, over RCCL, and vLLM's `aqueduct` weight-transfer backend lands it in the
live parameters inside each vLLM worker. No full tensor is gathered on the trainer, and none passes through this
engine on the rollout side.

- Trainer workers (the MaxText engine's JAX processes, one per GPU) build Aqueduct's sender on the first `prepare`.
  JAX process 0 mints one comm id per vLLM replica, and `build_topology` hands each rollout worker its replica's
  transport config. `send_weights` takes the training engine (`consumes_training_engine`) and sends from its live
  arrays.
- Rollout workers only pass the config on: `receive_weights` returns a `weight_transfer` request, which verl's vLLM
  adapter turns into the backend's init, start, update and finish calls.

Needs rocm_aqueduct installed where vLLM runs (it registers the vLLM backend through `vllm.general_plugins`), vLLM
started with `weight_transfer_config={"backend": "aqueduct"}`, as many trainer GPUs as each replica's TP under the
pairs layout (see `layout`), and a verl whose trainer worker honours `consumes_training_engine`, whose vLLM adapter
takes `wire_format="weight_transfer"` and whose manager honours `needs_kv_cache_released`. A verl without the last
one releases and restores the KV cache around every sync, which works but costs seconds.

Args (engine_kwargs["aqueduct"]):
    model (str): Aqueduct's plan key, e.g. "qwen3-30b-a3b".
    rollout_tp (int): Every vLLM replica's tensor-parallel size.
    replicas (int): vLLM replicas every sync reaches. Default 1.
    dtype (str): Wire dtype, "bfloat16" or "float8_e4m3fn". Default "bfloat16".
    expert_parallel (bool): Whether vLLM runs expert parallel. Default False.
    layout (str): "pairs" (default) reshards on the trainer and sends trainer GPU k to vLLM rank k, so the trainer
        GPUs must equal each replica's TP; it runs on any RCCL. "direct" sends each vLLM rank's shard in pieces
        straight from the trainer GPUs that hold them, to any TP, also on any RCCL. "rail" sends trainer GPU k to
        one vLLM GPU, which forwards over its node's GPU links to every replica, so the network carries one
        replica's bytes; every replica must sit on one node, with as many GPUs in all as the trainer. "m2n" sends
        straight from the training split over nccl_m2n, to any TP; it needs RCCL with nccl_m2n where both sides
        run (Dockerfile.maxtext builds it), NCCL_M2N_LIBRARY, and cuMem and GIN on. The Qwen3-30B-A3B launcher
        picks m2n where the library is installed and sets the rest.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import sys
from typing import Any

from rocm_aqueduct.loop.trainer import AqueductTransferEngine, HandoffFleet, flatten_state

from verl.checkpoint_engine.base import CheckpointEngine, CheckpointEngineRegistry

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _on_trainer() -> bool:
    """A MaxText trainer worker runs JAX's distributed job; a rollout's checkpoint worker never imports JAX."""
    jax = sys.modules.get("jax")
    return jax is not None and jax.distributed.is_initialized()


def _live_params(session) -> dict:
    """The session's live arrays under the names Aqueduct's plan uses."""
    return flatten_state({"base": session.stacked_weights()})


@CheckpointEngineRegistry.register("aqueduct")
class AqueductCheckpointEngine(CheckpointEngine):
    """Aqueduct between a MaxText trainer and vLLM replicas. See the module docstring.

    Args:
        bucket_size (int): Unused: no bucket crosses this engine. Accepted for signature compatibility.
        is_master (bool): Unused; accepted for signature compatibility with the other engines.
    """

    consumes_training_engine = True
    wire_format = "weight_transfer"
    # Each vLLM rank receives into one shard-sized buffer, which has to fit outside vLLM's
    # gpu_memory_utilization; the KV cache then stays allocated across syncs.
    needs_kv_cache_released = False

    def __init__(
        self,
        bucket_size: int,
        is_master: bool = False,
        *,
        model: str,
        rollout_tp: int,
        replicas: int = 1,
        dtype: str = "bfloat16",
        expert_parallel: bool = False,
        layout: str = "pairs",
    ):
        if layout not in ("pairs", "direct", "rail", "m2n"):
            raise ValueError(f"aqueduct: layout is 'pairs', 'direct', 'rail' or 'm2n', not {layout!r}")
        self.bucket_size = bucket_size
        self.is_master = is_master
        self.model = model
        self.rollout_tp = int(rollout_tp)
        self.replicas = int(replicas)
        self.dtype = dtype
        self.expert_parallel = bool(expert_parallel)
        self.layout = layout
        self._sending: tuple[HandoffFleet, AqueductTransferEngine] | None = None
        self._config: dict | None = None  # a rollout worker's replica config, from build_topology

    def prepare(self) -> dict[str, Any]:
        """On a trainer worker, build the sender once; JAX process 0 reports every replica's config."""
        if not _on_trainer():
            return {"side": "rollout", "host": socket.gethostname()}
        import jax

        if self._sending is None:
            fleet = HandoffFleet(
                jax.device_count(), self.rollout_tp, copies=self.replicas, vllm_ep=self.expert_parallel
            )
            sender = AqueductTransferEngine(
                fleet, self.model, "", dtype=self.dtype, layout=self.layout, one_comm=self.layout != "m2n"
            )
            if self.layout != "pairs":
                # direct, rail and m2n read each array's training split into the replicas' configs, which verl
                # hands the rollout before the first send.
                from verl_hardware_plugin.accelerators.rocm.primus.maxtext.engine import training_session

                session = training_session()
                if session is None:
                    raise RuntimeError(
                        f"aqueduct: the {self.layout} layout needs this process's MaxText training session"
                    )
                fleet.mesh = session.mesh
                sender.configure(_live_params(session))
            self._sending = (fleet, sender)
        fleet, _ = self._sending
        configs = fleet.configs if jax.process_index() == 0 else None
        return {"side": "trainer", "rollout_tp": self.rollout_tp, "layout": self.layout, "configs": configs}

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
        """Give every rollout worker its replica's config; rollout workers come replica by replica, rank by rank."""
        trainers, rollouts = metadata[:actor_wg_world_size], metadata[actor_wg_world_size:]
        if any(m["side"] != "trainer" for m in trainers) or any(m["side"] != "rollout" for m in rollouts):
            raise RuntimeError(
                "aqueduct: the actor workers must be a MaxText trainer's (a JAX distributed job) and the rollout "
                "workers must not run JAX"
            )
        carried = [m["configs"] for m in trainers if m["configs"] is not None]
        if len(carried) != 1:
            raise RuntimeError(f"aqueduct: JAX process 0 alone carries the replicas' configs; {len(carried)} did")
        (configs,) = carried
        tp = trainers[0]["rollout_tp"]
        if rollout_world_size != len(configs) * tp:
            raise ValueError(
                f"aqueduct: {rollout_world_size} rollout workers are not {len(configs)} replicas x tp={tp}; set "
                "engine_kwargs.aqueduct.replicas and rollout_tp to the rollout's"
            )
        hosts = sorted({m["host"] for m in rollouts})
        if trainers[0]["layout"] == "rail" and len(hosts) > 1:
            raise ValueError(
                f"aqueduct: the rail layout forwards over one node's GPU links, so every replica must sit on one "
                f"node; the rollout workers sit on {hosts}"
            )
        return {}, {"config": [configs[i // tp] for i in range(rollout_world_size)]}

    def init_process_group(self, config: dict | None = None):
        """Keep a rollout worker's replica config; a trainer's sender already holds them all."""
        self._config = config

    def finalize(self):
        """Nothing to free: the sender joins its links at the first send and keeps them across syncs."""

    async def send_weights(self, weights, global_steps: int | None = None):
        """Send from the training engine's live arrays (`weights` is the MaxText engine itself)."""
        if self._sending is None:
            raise RuntimeError("aqueduct: prepare must run on this trainer worker before send_weights")
        fleet, sender = self._sending
        fleet.mesh = weights.session.mesh
        await asyncio.to_thread(sender.update_weights, _live_params(weights.session))

    async def receive_weights(self, global_steps: int | None = None) -> dict:
        """The request verl's vLLM adapter drives; the weights land inside the vLLM workers."""
        if self._config is None:
            raise RuntimeError("aqueduct: build_topology gave this rollout worker no replica config")
        return {"init_info": {"config": self._config}, "update_info": {}}
