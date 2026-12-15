#!/usr/bin/env bash
# Fully async GRPO on Qwen3-30B-A3B: one 8-GPU trainer node (Primus) and one 8-GPU vLLM rollout node.
#
#   PRIMUS_CONFIG=configs/qwen3_30b_a3b_megatron_grpo.yaml MODEL_PATH=/models/Qwen3-30B-A3B \
#   TRAIN_FILES=dapo/train.parquet VAL_FILES=dapo/val.parquet \
#   bash run_qwen3_30b_a3b_grpo_async.sh [verl overrides ...]
#
# Run on the head node of a 2-node Ray cluster (RAY_ADDRESS=<head>:<port>). The Primus YAML sets
# the trainer's parallelism and optimizer; the module's framework selects Megatron or MaxText.
# Megatron: packed THD sequences with context parallelism (from the YAML) and dynamic batch size,
# each GPU taking up to PPO_MAX_TOKEN_LEN_PER_GPU tokens per micro-batch.
# MaxText: PRIMUS_CONFIG=configs/qwen3_30b_a3b_maxtext_grpo.yaml TRAIN_BATCH_SIZE=8 PPO_MINI_BATCH_SIZE=8;
# the mini-batch (prompts * ROLLOUT_N) must fill the YAML's compiled batch of 64 sequences.
# NUM_WARMUP_BATCHES (1 by default) is how many batches vLLM generates ahead of the trainer. With 0 and
# PARAMETER_SYNC_STEP=1 the loop is synchronous: generation and training take turns, every batch comes
# from the latest weights, and each weight update sits between them.
# TRAINER_NNODES x TRAINER_GPUS_PER_NODE and ROLLOUT_NNODES x ROLLOUT_GPUS_PER_NODE size the two sides
# (1 x 8 each by default); the rollout runs ROLLOUT_GPUS / ROLLOUT_TP vLLM replicas.
# CHECKPOINT_ENGINE=aqueduct (MaxText only) syncs each trainer GPU's own shard into vLLM with rocm_aqueduct
# instead of the nccl engine's full tensors. AQUEDUCT_LAYOUT picks the wire:
#   m2n    nccl_m2n sends from the training split to any ROLLOUT_TP. The default where NCCL_M2N_LIBRARY names
#          the library (Dockerfile.maxtext builds it).
#   direct each vLLM rank's shard goes in pieces straight from the trainer GPUs holding them, to any ROLLOUT_TP,
#          on any RCCL.
#   rail   trainer GPU k sends to one vLLM GPU, which forwards to every replica over the node's GPU links;
#          ROLLOUT_NNODES=1, and the trainer GPUs must equal the rollout's. vLLM then defaults to 0.7 of each
#          GPU instead of 0.8, to leave its transfer room.
#   pairs  the default elsewhere: trainer GPU k sends to vLLM rank k, so the trainer GPUs must equal ROLLOUT_TP.
# Every layout gives each Ray worker the RCCL settings m2n needs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRIMUS_CONFIG="${PRIMUS_CONFIG:-${HERE}/configs/qwen3_30b_a3b_megatron_grpo.yaml}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
MAX_TOKENS=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
TRAINER_NNODES="${TRAINER_NNODES:-1}"
TRAINER_GPUS_PER_NODE="${TRAINER_GPUS_PER_NODE:-8}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-1}"
ROLLOUT_GPUS_PER_NODE="${ROLLOUT_GPUS_PER_NODE:-8}"
ROLLOUT_TP="${ROLLOUT_TP:-4}"

EXTRA=()
if [ -n "${MAXTEXT_MEM_FRACTION:-}" ]; then
  EXTRA+=(actor_rollout_ref.actor.maxtext.mem_fraction="${MAXTEXT_MEM_FRACTION}"
          actor_rollout_ref.ref.maxtext.mem_fraction="${MAXTEXT_MEM_FRACTION}")
fi
if [ -n "${RAY_ADDRESS:-}" ]; then
  EXTRA+=(+ray_kwargs.ray_init.address="${RAY_ADDRESS}")
fi
# Megatron YAMLs name the model in hf_path; MODEL_PATH overrides it and is required for MaxText.
if [ -n "${MODEL_PATH:-}" ]; then
  EXTRA+=(actor_rollout_ref.model.path="${MODEL_PATH}")
fi
CHECKPOINT_ENGINE="${CHECKPOINT_ENGINE:-nccl}"
if [ "${CHECKPOINT_ENGINE}" = aqueduct ]; then
  if [ -z "${AQUEDUCT_LAYOUT:-}" ]; then
    AQUEDUCT_LAYOUT=pairs
    if [ -f "${NCCL_M2N_LIBRARY:-}" ]; then AQUEDUCT_LAYOUT=m2n; fi
  fi
  ENGINE_KWARGS=actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.aqueduct
  EXTRA+=(
    +${ENGINE_KWARGS}.model="${AQUEDUCT_MODEL:-qwen3-30b-a3b}"
    +${ENGINE_KWARGS}.rollout_tp="${ROLLOUT_TP}"
    +${ENGINE_KWARGS}.replicas=$((ROLLOUT_NNODES * ROLLOUT_GPUS_PER_NODE / ROLLOUT_TP))
    +${ENGINE_KWARGS}.layout="${AQUEDUCT_LAYOUT}"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.weight_transfer_config.backend=aqueduct
  )
  if [ "${AQUEDUCT_LAYOUT}" = rail ]; then
    # Rail's receive into two TP=4 replicas of Qwen3-30B-A3B peaks at 35.9 GiB per GPU (its buffers and the
    # parameters rebuilt from them), more than 0.8 leaves beside vLLM once RCCL's cuMem buffers are in; the
    # first sync then fails with HSA_STATUS_ERROR_OUT_OF_RESOURCES (HIP error 701). This workload's KV cache
    # needs far less than 0.7.
    ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.7}"
  fi
  # nccl_m2n needs RCCL's cuMem path, and GIN for the GPU-initiated sends between nodes. Direct needs the same
  # settings once its comm puts a trainer process and a vLLM rank on one node: without them RCCL's setup of
  # that comm fails. Every layout gets them, since vLLM also generates faster with them. Quoted, since Ray's
  # env_vars take strings only.
  # Copy of run_qwen3_30b_a3b_grpo_async.sh for hosts without PCI P2PDMA (kernel 5.15 here): RCCL's cuMem
  # buffers can only be registered with the NIC through DMA-BUF, which without P2PDMA stages through host
  # memory (~6 GB/s against ~95 GB/s on peer memory). AQUEDUCT_RCCL_M2N_ENV=0 keeps the container's
  # NCCL_CUMEM_ENABLE=0, which only the pairs layout runs with between two nodes.
  if [ "${AQUEDUCT_RCCL_M2N_ENV:-1}" = 1 ]; then
    for kv in NCCL_CUMEM_ENABLE=1 NCCL_DMABUF_ENABLE=1 NCCL_ENV_PLUGIN=none NCCL_GIN_ENABLE=1 NCCL_GIN_TYPE=2; do
      EXTRA+=("+ray_kwargs.ray_init.runtime_env.env_vars.${kv%%=*}='${kv#*=}'")
    done
  fi
  # Space-separated KEY=VALUE pairs for every Ray worker, trainer and vLLM alike, e.g.
  # AQUEDUCT_RAY_ENV="AMD_RECV_WINDOW=2", which both ends of a windowed receive read.
  for kv in ${AQUEDUCT_RAY_ENV:-}; do
    EXTRA+=("+ray_kwargs.ray_init.runtime_env.env_vars.${kv%%=*}='${kv#*=}'")
  done
fi

python3 -m verl_hardware_plugin.accelerators.rocm.launch "${PRIMUS_CONFIG}" \
  trainer.v1.trainer_mode=separate_async \
  trainer.v1.separate_async.parameter_sync_step="${PARAMETER_SYNC_STEP:-1}" \
  trainer.v1.separate_async.num_warmup_batches="${NUM_WARMUP_BATCHES:-1}" \
  actor_rollout_ref.hybrid_engine=false \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=false \
  actor_rollout_ref.actor.use_kl_loss=false \
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-16}" \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU:-${MAX_TOKENS}}" \
  actor_rollout_ref.actor.clip_ratio_high="${CLIP_RATIO_HIGH:-0.28}" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="${ROLLOUT_N:-8}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.8}" \
  actor_rollout_ref.rollout.nnodes="${ROLLOUT_NNODES}" \
  actor_rollout_ref.rollout.n_gpus_per_node="${ROLLOUT_GPUS_PER_NODE}" \
  actor_rollout_ref.rollout.checkpoint_engine.backend="${CHECKPOINT_ENGINE}" \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKENS}" \
  data.train_files="${TRAIN_FILES:?set TRAIN_FILES}" \
  data.val_files="${VAL_FILES:-${TRAIN_FILES}}" \
  data.train_batch_size="${TRAIN_BATCH_SIZE:-16}" \
  data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
  data.max_response_length="${MAX_RESPONSE_LENGTH}" \
  data.truncation=left \
  data.filter_overlong_prompts=false \
  trainer.nnodes="${TRAINER_NNODES}" \
  trainer.n_gpus_per_node="${TRAINER_GPUS_PER_NODE}" \
  trainer.project_name="${PROJECT_NAME:-verl_rocm_primus}" \
  trainer.experiment_name="${EXPERIMENT_NAME:-qwen3_30b_a3b_grpo_async}" \
  trainer.total_epochs=100 \
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS:-100}" \
  trainer.test_freq=0 \
  trainer.val_before_train=false \
  trainer.save_freq=-1 \
  trainer.logger="${TRAINER_LOGGER:-[console]}" \
  "${EXTRA[@]}" \
  "$@"
