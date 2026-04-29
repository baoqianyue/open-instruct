# OLMo3 Post-training 全流程与 open-instruct 代码导读

本文面向“掌握 OLMo3 post-training 的完整代码路径”。它和已有的 `olmo3_training_flow_code_guide_cn.md` 互补：前者主要梳理 OLMo-core 中 Base 训练、midtraining、long-context extension；本文聚焦 post-training，尤其是新 clone 的 `open-instruct` 仓库。

本文依据本地仓库代码整理：

- `open-instruct/docs/olmo3.md`
- `open-instruct/scripts/train/olmo3/README.md`
- `open-instruct/scripts/train/olmo3/*.sh`
- `open-instruct/open_instruct/*.py`
- `OLMo-core/src/scripts/train/sft/*.py`
- 本地已有 OLMo3 训练导读文档中对 `OLMo3.pdf` 的阶段划分总结

需要先明确一个边界：OLMo3 的 post-training 不是全部在 `open-instruct` 中完成。官方复现实验里，**SFT 迁移到 OLMo-core 训练**，因为 OLMo-core 的 SFT 吞吐和数据装载效率更好；**DPO 和 RL 主要由 open-instruct 启动和训练**。`open-instruct` 在 SFT 阶段仍然承担数据准备、tokenizer/chat template 管理、复现实验脚本索引的角色。

## 1. Post-training 总览

OLMo3 的 post-training 可以按产物分成三条主线：

```text
Base / long-context checkpoint
  |
  +-- Think SFT
  |     +-- Think DPO
  |           +-- Think RL
  |
  +-- Instruct SFT
  |     +-- Instruct DPO
  |           +-- Instruct RL
  |
  +-- RL-Zero from base
        +-- Math / Code / Instruction Following / General / Mix
```

从代码仓库看，关键入口如下：

| 阶段 | 主要脚本 | 训练入口 | 说明 |
|---|---|---|---|
| SFT 数据转换 | `open-instruct/scripts/data/convert_sft_data_for_olmocore.py` | `open_instruct/numpy_dataset_conversion.py` | 把 HF/Tulu 风格 SFT 数据转成 OLMo-core 可读的 numpy mmap 格式 |
| Think/Instruct SFT | `open-instruct/scripts/train/olmo3/*_sft.sh` | `OLMo-core/src/scripts/train/sft/Olmo-3-7B-SFT.py`, `Olmo-3-32B-SFT.py` | 用 OLMo-core 训练 next-token SFT |
| Think/Instruct DPO | `open-instruct/scripts/train/olmo3/*_dpo.sh` | `open_instruct/dpo_tune_cache.py` | 用 preference pairs 训练 DPO，通常通过 Accelerate + DeepSpeed |
| OLMo-core DPO 试验 | `open-instruct/scripts/train/olmo3/7b_instruct_dpo_olmocore.sh` | `open_instruct/dpo.py`, `open_instruct/olmo_core_train_modules.py` | 用 OLMo-core Trainer 跑 DPO 的路径 |
| Think/Instruct RL | `open-instruct/scripts/train/olmo3/*_rl.sh` | `open_instruct/grpo_fast.py` | Ray + vLLM rollout + DeepSpeed learner 的 GRPO/DAPO 训练 |
| RL-Zero | `open-instruct/scripts/train/olmo3/7b_rlzero_*.sh` | `open_instruct/grpo_fast.py` | 从 base 模型直接做可验证奖励 RL |

`open-instruct/scripts/train/olmo3/README.md` 是复现实验总索引，列出了 7B/32B Instruct、Think、RL-Zero 的脚本、Beaker 链接、W&B 链接和对应 commit。实际排查某个模型时，建议先从这个 README 找到官方脚本，再顺着脚本进入 Python 入口。

## 2. 仓库职责分工

### 2.1 OLMo-core 负责什么

OLMo-core 在 post-training 中主要负责 SFT。SFT 本质上仍然是 next-token prediction，只是 loss mask 会屏蔽 prompt/system/user 部分，只训练 assistant response 部分。它非常适合复用 OLMo-core 的高效 Transformer、FSDP/HSDP、context parallel、numpy dataset dataloader 和 checkpoint 逻辑。

本地 OLMo-core 的 SFT 入口：

```text
OLMo-core/src/scripts/train/sft/
  +-- Olmo-3-7B-SFT.py
  +-- Olmo-3-32B-SFT.py
  +-- Olmo-2-7B-SFT.py
  +-- README.md
```

注意：`open-instruct/scripts/train/olmo3/*_sft.sh` 中有些历史脚本写的是 `src/scripts/train/sft/OLMo-sft.py`，这是复现实验当时 OLMo-core commit 里的路径。你当前本地 OLMo-core 仓库里对应入口是 `Olmo-3-7B-SFT.py` 和 `Olmo-3-32B-SFT.py`。复现旧实验时应以脚本 README 中记录的 commit 为准；理解当前代码时以本地文件名为准。

### 2.2 open-instruct 负责什么

open-instruct 主要负责：

- SFT 前的数据混合、tokenization、chat template 应用、numpy 格式转换。
- DPO 的 preference pair 数据加载、chosen/rejected tokenization、reference logprob cache、DPO loss。
- RL 的 prompt 数据流、vLLM 采样、verifier reward、Ray actor 调度、learner 更新、checkpoint/eval。
- OLMo3 release/eval 相关 tokenizer 和 chat template 约定。

关键文件：

```text
open-instruct/
  docs/olmo3.md
  scripts/train/olmo3/*.sh
  scripts/data/convert_sft_data_for_olmocore.py
  open_instruct/dataset_transformation.py
  open_instruct/numpy_dataset_conversion.py
  open_instruct/dpo_tune_cache.py
  open_instruct/dpo_utils.py
  open_instruct/grpo_fast.py
  open_instruct/grpo_utils.py
  open_instruct/data_loader.py
  open_instruct/ground_truth_utils.py
  open_instruct/vllm_utils.py
  open_instruct/model_utils.py
```

## 3. SFT: 从 HF 数据到 OLMo-core 训练

### 3.1 SFT 的整体流向

```text
HF dataset / dataset mixer
  -> open_instruct.dataset_transformation.get_cached_dataset_tulu()
  -> sft_tulu_tokenize_and_truncate_v1
  -> sft_tulu_filter_v1
  -> open_instruct.numpy_dataset_conversion.convert_hf_to_numpy_sft()
      +-- token_ids_part_*.npy
      +-- labels_mask_part_*.npy
      +-- token_ids_part_*.csv.gz
      +-- tokenizer/
      +-- dataset_statistics.{json,txt}
  -> OLMo-core NumpyPackedFSLDatasetConfig
  -> OLMo-core TransformerTrainModule
  -> Trainer.fit()
```

SFT 数据转换入口是：

```text
open-instruct/scripts/data/convert_sft_data_for_olmocore.py
```

这个脚本的职责是读取 `dataset_mixer_list`，应用 tokenizer 和 chat template，把数据写成 OLMo-core 可直接消费的 numpy mmap 格式。核心输出有三类：

- `token_ids_part_*.npy`：连续 token id。
- `labels_mask_part_*.npy`：bool mask，`1` 表示参与 loss，`0` 表示被屏蔽。
- `token_ids_part_*.csv.gz`：文档边界，用于 packed dataset 的 document boundary 和 attention masking。

SFT 训练入口在 OLMo-core：

```text
OLMo-core/src/scripts/train/sft/Olmo-3-7B-SFT.py
OLMo-core/src/scripts/train/sft/Olmo-3-32B-SFT.py
```

其中 `build_sft_dataset()` 使用：

```python
NumpyPackedFSLDatasetConfig(
    paths=[".../token_ids_part_*.npy"],
    label_mask_paths=[".../labels_mask_*.npy"],
    generate_doc_lengths=True,
    long_doc_strategy=LongDocStrategy.truncate,
    sequence_length=seq_len,
)
```

这里的核心点是：SFT 不是简单地把每条样本 padding 到固定长度，而是把 token 流 pack 起来，再通过 label mask 和文档边界控制 loss 与 attention。这样可以提升吞吐，但要求 tokenizer、EOS、chat template、document boundary 都保持一致。

### 3.2 SFT 的 batch 与并行配置

`Olmo-3-7B-SFT.py` 中的 `BatchSizeConfig` 负责根据 `seq_len`、`global_batch_size`、world size 和 GPU 类型推导：

- `rank_microbatch_size_tokens`
- `rank_microbatch_size_sequences`
- `grad_accum_steps`
- `cp_degree`

关键逻辑：

```text
如果 sequence_length > 单 rank 可承受 token 数:
  启用 context parallelism

如果 rank_batch_size_tokens 太大:
  增加 gradient accumulation steps

最终校验:
  global_batch_size_tokens
    == rank_microbatch_size_tokens * dp_world_size * grad_accum_steps
```

OLMo3 SFT 典型配置：

| 模型 | SFT 脚本 | seq_len | global batch tokens | 训练轮数 | LR |
|---|---|---:|---:|---:|---:|
| 7B Think SFT | `7b_think_sft.sh` | 32768 | 1048576 | 2 | 5e-5 |
| 7B Instruct SFT | `7b_instruct_sft.sh` | 32768 | 1048576 | 2 | 8e-5 |
| 32B Instruct SFT | `32b_instruct_sft.sh` | 32768 | 4194304 | 2 | 8e-5 |

OLMo-core SFT 训练模块使用：

```text
TransformerTrainModuleConfig
  optim = SkipStepAdamWConfig(lr=..., weight_decay=0.0, betas=(0.9, 0.95))
  scheduler = LinearWithWarmup(warmup_fraction=0.03, alpha_f=0.0)
  dp_config = HSDP, param bf16, reduce fp32
  cp_config = llama3/zig_zag, 仅长上下文需要
  ac_config = selected feed_forward activation checkpointing
```

和 pretraining 相比，SFT 的显著差异是：

- `weight_decay=0.0`，而 pretraining 通常对多数权重做 weight decay。
- 数据来自 instruction/thinking/tool-use mixture，不是 Dolma token mix。
- loss 由 `labels_mask` 控制，prompt 通常不参与训练。
- 常用 32K 上下文，必要时启用 context parallel。

### 3.3 Think SFT 与 Instruct SFT 的区别

Think SFT 的目标是让模型生成 reasoning trace，通常涉及 `<think>` 或类似思考格式。Instruct SFT 的目标是通用指令跟随、工具调用、对话可靠性。

实际代码中二者的关键差异不在训练循环，而在：

- 数据 mixture。
- tokenizer。
- chat template。
- 是否在 generation prompt 里注入 `<think>`。
- 后续 DPO/RL 使用的 checkpoint。

`open-instruct/docs/olmo3.md` 明确指出 OLMo3 的 tokenizer/chat template 有历史差异。对理解训练结果很关键：

- Instruct 模型主要使用 `allenai/olmo-3-tokenizer-instruct-dev` 做训练/中间评估。
- Think SFT 为避免 `<think>` 被错误 mask，可能用 Instruct chat template 做 tokenization。
- Think eval 和 post-SFT 阶段需要能在 `add_generation_prompt` 中加入 `<think>` 的 think template。
- release tokenizer 可能加入 OLMo identity system prompt，和训练 tokenizer 不完全相同。

因此排查 OLMo3 post-training 时，不要只看 model checkpoint。必须同时看 tokenizer repo、`chat_template.jinja`、`tokenizer_config.json` 和脚本里的 `--chat_template_name`。

## 4. DPO: preference tuning 流程

### 4.1 DPO 脚本入口

OLMo3 DPO 复现实验主要在：

```text
open-instruct/scripts/train/olmo3/7b_think_dpo.sh
open-instruct/scripts/train/olmo3/7b_instruct_dpo.sh
open-instruct/scripts/train/olmo3/32b_think_dpo.sh
open-instruct/scripts/train/olmo3/32b_instruct_dpo.sh
```

这些脚本通常通过 `mason.py` 启动 Beaker 作业，再用 Accelerate + DeepSpeed 跑：

```text
accelerate launch
  --mixed_precision bf16
  --use_deepspeed
  --deepspeed_config_file configs/ds_configs/stage3_no_offloading_accelerate.conf
  open_instruct/dpo_tune_cache.py
```

典型参数：

```text
--model_name_or_path <SFT checkpoint>
--tokenizer_name <same checkpoint or tokenizer>
--mixer_list / --dataset_mixer_list <preference datasets and weights>
--max_seq_length 8192 or 16384
--per_device_train_batch_size 1
--gradient_accumulation_steps 2 or 4
--learning_rate 1e-6 or smaller
--lr_scheduler_type linear
--weight_decay 0.0
--gradient_checkpointing
--chat_template_name olmo123 / olmo_thinker
--oe_eval_tasks ...
```

7B Instruct DPO 示例使用 4 节点、每节点 8 卡、`max_seq_length=16384`、`gradient_accumulation_steps=4`、`learning_rate=1e-6`。32B Instruct DPO 示例使用 8 节点、64 进程、`max_seq_length=8192`、`gradient_accumulation_steps=2`、`learning_rate=1e-6`。

### 4.2 DPO Python 主流程

DPO 主入口：

```text
open_instruct/dpo_tune_cache.py
```

核心流程：

```text
main(args, tokenizer_config)
  -> Accelerator(...)
  -> setup tokenizer
  -> get_cached_dataset_tulu(...)
       transform_fn:
         preference_tulu_tokenize_and_truncate_v1
         preference_tulu_filter_v1
  -> load AutoConfig / AutoModelForCausalLM
  -> optional LoRA / QLoRA
  -> build DataLoader
  -> build AdamW optimizer and LR scheduler
  -> accelerator.prepare(...)
  -> build_reference_logprobs_cache(...)
  -> training loop
       policy_chosen_logps, policy_rejected_logps = forward_fn(model, batch)
       losses, chosen_rewards, rejected_rewards = compute_loss(...)
       backward / optimizer.step / scheduler.step
       log reward accuracy, margin, chosen/rejected logps
```

DPO 数据是 preference pair。每个样本至少包含 chosen 和 rejected 两条 response。tokenization 后常见字段包括：

```text
chosen_input_ids
chosen_labels
rejected_input_ids
rejected_labels
index
```

`index` 很重要，因为 reference logprob cache 会按样本 index 取回 reference model 对 chosen/rejected 的 logprob。

### 4.3 DPO loss

DPO loss 在：

```text
open_instruct/dpo_utils.py
```

核心公式对应代码：

```python
pi_logratios = policy_chosen_logps - policy_rejected_logps
ref_logratios = reference_chosen_logps - reference_rejected_logps
logits = pi_logratios - ref_logratios
losses = -F.logsigmoid(beta * logits)
```

直观理解：

- policy 比 reference 更偏好 chosen，相对 rejected 的 log ratio 越高，loss 越低。
- `beta` 控制偏好优化强度。
- OLMo3 脚本默认常用 `dpo_norm`，它仍需要 reference model/cache，但使用 average log probability 风格，减轻长度差异对偏好比较的影响。

`DPOExperimentConfig` 支持几种 loss：

| loss_type | 是否需要 reference | 说明 |
|---|---|---|
| `dpo` | 是 | 标准 DPO |
| `dpo_norm` | 是 | 对 logprob 做平均的 DPO 变体 |
| `simpo` | 否 | 不使用 reference model |
| `wpo` | 是 | Weighted Preference Optimization |

OLMo3 DPO 复现实验重点看 `dpo_norm`。

### 4.4 Reference logprob cache

`dpo_tune_cache.py` 在训练前会构建 reference cache：

```text
reference_cache = build_reference_logprobs_cache(...)
```

这一步会让当前初始模型，也就是 SFT checkpoint，对整个 DPO 训练集的 chosen/rejected response 计算 logprob，并保存到：

```text
REFERENCE_LOGPROBS_CACHE_PATH
默认 /weka/oe-adapt-default/allennlp/deletable_reference_logprobs_cache
```

训练时不再额外加载一个 reference model，而是按 batch 的 `index` 从 cache 取：

```python
ref_logps = reference_cache[batch["index"]]
```

这个设计减少了显存占用和训练时 forward 次数，但要求：

- 数据集顺序和 index 稳定。
- cache hash 正确覆盖数据、tokenizer、transform 参数。
- 改了 chat template 或 max length 后必须重新 cache。

### 4.5 OLMo-core DPO 路径

仓库里还有一条 OLMo-core DPO 路径：

```text
open-instruct/scripts/train/olmo3/7b_instruct_dpo_olmocore.sh
open_instruct/dpo.py
open_instruct/olmo_core_train_modules.py
```

这条路径用 `torchrun` 启动，并传入：

```text
--config_name olmo3_7B
--fsdp_shard_degree 32
--fsdp_num_replicas 1
--activation_memory_budget 0.1
```

`open_instruct/olmo_core_train_modules.py` 中的 `DPOTrainModule` 继承 OLMo-core 的 `TransformerTrainModule`，把 DPO 训练接入 OLMo-core Trainer。它做了几件关键事：

- 用 `DPOLMHead` 返回 per-token logprob，而不是普通 CE loss。
- 按 chosen/rejected batch 拆 micro-batch。
- 调用 `dpo_utils.compute_loss()` 计算 DPO loss。
- 复用 OLMo-core 的 FSDP/HSDP、scheduler、gradient clipping、metric 记录。

这条路径说明 open-instruct 正在把部分偏好训练能力接到 OLMo-core，但 OLMo3 官方 README 仍强调：SFT 用 OLMo-core，DPO/RL 用 open-instruct 是主线。

## 5. RL: GRPO/DAPO 训练流程

### 5.1 RL 脚本入口

OLMo3 RL 复现实验主要在：

```text
open-instruct/scripts/train/olmo3/7b_think_rl.sh
open-instruct/scripts/train/olmo3/7b_instruct_rl.sh
open-instruct/scripts/train/olmo3/32b_think_rl.sh
open-instruct/scripts/train/olmo3/32b_instruct_rl.sh
```

它们最终进入：

```text
open_instruct/grpo_fast.py
```

典型启动形式：

```text
python mason.py
  -- source configs/beaker_configs/ray_node_setup.sh
  && source configs/beaker_configs/code_api_setup.sh
  && python open_instruct/grpo_fast.py ...
```

这说明 RL 不是一个单进程训练脚本，而是 Ray 分布式系统：

- learner 进程负责训练 policy。
- vLLM engines 负责高吞吐 rollout。
- verifier/reward 逻辑负责打分。
- Ray queue 和 ActorManager 负责 prompt、completion、reward、训练 batch 之间的数据流。

### 5.2 RL 的高层数据流

```text
Prompt dataset
  -> setup_datasets()
  -> prompt_Q
  -> vLLM engines generate N samples per prompt
  -> verifier functions compute rewards
  -> data prep / inference_results_Q
  -> PolicyTrainerRayProcess.train_batch()
       compute local policy logprobs
       compute old logprobs
       compute advantages
       compute GRPO/DAPO loss
       DeepSpeed backward + step
  -> sync policy weights to vLLM
  -> local eval / Beaker eval / checkpoint
```

`grpo_fast.py` 的 `main()` 做了完整编排：

```text
make_tokenizer()
setup_runtime_variables()
setup_experiment_tracking()
ray.init()
initialize_tools_and_envs()
setup_datasets()
create_generation_configs()
create_model_and_optimizer()
run_training()
push_folder_to_hub()
cleanup_training_resources()
```

### 5.3 GRPOExperimentConfig 关键参数

`open_instruct/grpo_utils.py` 里的 `GRPOExperimentConfig` 是 RL 主配置。OLMo3 脚本里最重要的参数如下：

| 参数 | 含义 |
|---|---|
| `num_samples_per_prompt_rollout` | 每个 prompt 采样多少个 completion，OLMo3 常用 8 |
| `num_unique_prompts_rollout` | 每轮 rollout 的 unique prompt 数，常用 32 或 64 |
| `num_mini_batches` | 一轮 rollout 切成多少 mini-batch 更新 |
| `num_epochs` | 对同一批 rollout 数据训练几轮，常用 1 |
| `learning_rate` | RL 阶段 LR，常见 1e-6 或 2e-6 |
| `beta` | KL penalty 系数，OLMo3 脚本多处设为 0.0 |
| `kl_estimator` | KL 估计器编号，常用 2 或 3；复现旧脚本时以对应 commit 的 parser 行为为准 |
| `response_length` | 最大 response token 数，Think/RL-Zero 可到 32768 |
| `pack_length` | prompt + response 打包后训练长度 |
| `deepspeed_stage` | learner 使用的 DeepSpeed stage，常用 3 |
| `num_learners_per_node` | 哪些节点放 learner GPU |
| `vllm_num_engines` | vLLM rollout engine 数量 |
| `vllm_tensor_parallel_size` | vLLM 每个 engine 的 TP 大小 |
| `apply_verifiable_reward` | 启用可验证奖励 |
| `llm_judge_model` | 部分任务使用 LLM judge |
| `code_api_url` | 代码任务调用外部执行/判题服务 |
| `active_sampling` | 根据 pass rate 等信号做主动采样 |

7B Instruct RL 示例：

```text
model_name_or_path = DPO checkpoint
chat_template_name = olmo123
num_samples_per_prompt_rollout = 8
num_unique_prompts_rollout = 64
learning_rate = 1e-6
response_length = 8192
pack_length = 11264
deepspeed_stage = 3
num_learners_per_node = 8
vllm_num_engines = 56
```

32B Instruct RL 示例：

```text
model_name_or_path = 32B DPO checkpoint
chat_template_name = olmo123
num_samples_per_prompt_rollout = 8
num_unique_prompts_rollout = 64
learning_rate = 2e-6
response_length = 16384
pack_length = 19456
num_nodes = 12
num_learners_per_node = 8 8 8 8
vllm_num_engines = 16
vllm_tensor_parallel_size = 4
gather_whole_model = False
```

Think RL 通常使用 `chat_template_name=olmo_thinker`，response length 更长，脚本里可到 32768。

### 5.4 GRPO/DAPO loss

loss 在：

```text
open_instruct/grpo_utils.py
```

核心函数：

```python
compute_grpo_loss(
    new_logprobs,
    ratio,
    advantages,
    ref_logprobs,
    config,
    tis_weights,
)
```

默认 `loss_fn=dapo` 时：

```python
pg_losses = -advantages * ratio
pg_losses2 = -advantages * clamp(ratio, 1 - clip_lower, 1 + clip_higher)
pg_loss_max = max(pg_losses, pg_losses2)
```

如果有 reference policy，则额外计算 KL：

```python
per_token_loss = pg_loss_max + beta * kl
```

在 OLMo3 脚本里 `beta=0.0` 很常见。这意味着训练主要由 reward/advantage 驱动，而不是强 KL regularization 驱动。但代码仍保留 reference policy、KL estimator 和相关校验能力。

`grpo_fast.py` 中训练 batch 的核心步骤是：

```text
local_logprobs = 当前 policy 对 rollout response 的 logprob
old_logprob = rollout 时 policy 或 vLLM logprob 的基线
ratio = exp(new_logprobs - old_logprob)
advantages = reward group 内归一化后的优势
pg_loss, kl = compute_grpo_loss(...)
masked_mean(per_token_loss, response_mask)
DeepSpeed backward / step
```

### 5.5 vLLM rollout 与权重同步

RL 需要不断生成新 completion。`grpo_fast.py` 里用 vLLM engines 做 rollout，用 learner 更新 policy。二者必须周期性同步权重。

相关文件：

```text
open_instruct/vllm_utils.py
open_instruct/actor_manager.py
open_instruct/grpo_fast.py
```

高层逻辑：

```text
learner policy 更新
  -> gather / broadcast weights
  -> vLLM engine 更新推理权重
  -> 下一轮 rollout 使用新 policy
```

32B 脚本中 `gather_whole_model=False` 和较大的 `vllm_tensor_parallel_size` 是为了避免整模型聚合带来的显存和通信压力。

### 5.6 Reward 与 verifier

RL 的 reward 入口是：

```text
open_instruct/ground_truth_utils.py
  -> build_all_verifiers()
```

脚本中的 reward 相关参数：

```text
--apply_verifiable_reward true
--ground_truths_key ground_truth
--llm_judge_model hosted_vllm/Qwen/Qwen3-32B
--code_api_url ...
--code_pass_rate_reward_threshold ...
--non_stop_penalty False
--mask_truncated_completions False/True
```

不同任务的 reward 来源不同：

- 数学：答案抽取、标准答案匹配、pass@k。
- 代码：调用代码执行服务或测试器。
- Instruction following：约束检查或 judge。
- General：可能依赖 LLM judge 或规则 verifier。

因此 OLMo3 的 RL 阶段不是“训练一个 reward model 再 PPO”的传统单一路径，而是更接近 RLVR：围绕可验证任务和 judge 构建 reward。

## 6. RL-Zero: 从 base 直接做 RL

RL-Zero 脚本：

```text
open-instruct/scripts/train/olmo3/7b_rlzero_math.sh
open-instruct/scripts/train/olmo3/7b_rlzero_code.sh
open-instruct/scripts/train/olmo3/7b_rlzero_instruction_following.sh
open-instruct/scripts/train/olmo3/7b_rlzero_general.sh
open-instruct/scripts/train/olmo3/7b_rlzero_mix.sh
```

它们仍然进入 `open_instruct/grpo_fast.py`，但起点不是 SFT/DPO checkpoint，而是 base checkpoint，例如：

```text
MODEL_NAME_OR_PATH="allenai/Olmo-3-1025-7B"
```

RL-Zero 的重点差异：

- 没有先经过 SFT 对齐。
- 数据集是 `Dolci-RLZero-*` 或其他 RLVR 数据。
- chat template 使用专门的 RL-Zero template，例如 `olmo_thinker_rlzero` 或 `olmo_thinker_code_rlzero`。
- 通常依赖明确可验证 reward，避免纯开放式偏好判断。
- response length 可以很长，例如 `16384`。

`dataset_transformation.py` 中的 `olmo_thinker_rlzero` template 会给模型加上解题格式要求，例如最后一行用 `Answer:` 给出答案。代码任务则用 `olmo_thinker_code_rlzero`，要求输出 Python code block。

这说明 RL-Zero 并不只是“把同一个 RL 脚本换成 base 模型”。它还换了 prompt style、answer format、reward verifier 和数据 mixture。

## 7. tokenizer 与 chat template 是 post-training 的高风险点

OLMo3 post-training 中最容易出错的不是 loss 函数，而是 tokenizer/chat template 不一致。

关键文件：

```text
open-instruct/docs/olmo3.md
open_instruct/dataset_transformation.py
```

`dataset_transformation.py` 中定义了很多 template：

```text
olmo
olmo_old
olmo_thinker
olmo_thinker_no_think_7b
olmo_thinker_no_think_sft_tokenization
olmo_thinker_rlzero
olmo_thinker_code_rlzero
olmo123
...
```

理解原则：

1. SFT tokenization 用的 template 决定哪些 token 被当成 prompt，哪些 token 参与 loss。
2. DPO tokenization 用的 template 决定 chosen/rejected 的 logprob 比较对象。
3. RL rollout 用的 template 决定模型实际看到的 prompt 和 generation prefix。
4. eval/release 用的 template 可能和训练 template 不完全一致，尤其涉及 OLMo identity system prompt。
5. Think 模型是否自动以 `<think>` 开始，取决于 `add_generation_prompt` 的 template 行为。

`docs/olmo3.md` 给出的实用结论：

- Instruct 训练/评估优先使用 `allenai/olmo-3-tokenizer-instruct-dev`。
- Instruct release 使用 `allenai/olmo-3-tokenizer-instruct-release`。
- Think SFT tokenization 为避免 `<think>` masking bug，可使用 instruct-dev template。
- Think post-SFT 阶段和评估使用能在 generation prompt 加 `<think>` 的 think-dev template。
- Think release 使用 think-release template，通常加入 OLMo identity。

工程上应始终把 checkpoint 和 tokenizer 当成一个整体产物。只复制权重，不复制或核对 tokenizer，很容易得到不可复现的 eval 结果。

## 8. 评测与保存

DPO 和 RL 脚本通常都带 `--oe_eval_tasks`，训练过程中或训练后自动发起 oe-eval/Beaker eval。常见任务包括：

```text
omega_500
minerva_math_500
livecodebench_codegeneration
aime 2024/2025 pass@32
zebralogic
bbh
popqa
mbppplus
mmlu
gpqa
codex_humanevalplus
alpaca_eval_v3
ifeval
agi_eval_english
```

SFT 由于在 OLMo-core 训练，常见流程是：

```text
OLMo-core checkpoint
  -> convert_checkpoint_to_hf.py
  -> 检查 tokenizer/chat template
  -> open-instruct/scripts/submit_eval_jobs.py
```

DPO/RL 在 open-instruct 中通常会：

- 写 `output_dir`。
- 可选 push to HuggingFace Hub。
- 在 Beaker 环境中复制到 `/output`。
- 通过 W&B 记录训练曲线。
- 通过 Beaker/Weka 发起 eval。

## 9. 按代码阅读的推荐顺序

如果目标是彻底读懂 OLMo3 post-training，建议按以下顺序读：

1. `open-instruct/scripts/train/olmo3/README.md`

   先建立官方模型和脚本映射。重点看 7B/32B、Think/Instruct、SFT/DPO/RL/RL-Zero 的矩阵。

2. `open-instruct/docs/olmo3.md`

   先理解 tokenizer 和 chat template 的历史原因，否则后面读脚本会误以为 `olmo_thinker`、`olmo123` 只是名字不同。

3. SFT 数据转换：

   ```text
   open-instruct/scripts/data/convert_sft_data_for_olmocore.py
   open_instruct/numpy_dataset_conversion.py
   open_instruct/dataset_transformation.py
   ```

   看 HF dataset 如何变成 `token_ids_part_*.npy` 和 `labels_mask_part_*.npy`。

4. OLMo-core SFT：

   ```text
   OLMo-core/src/scripts/train/sft/Olmo-3-7B-SFT.py
   OLMo-core/src/scripts/train/sft/Olmo-3-32B-SFT.py
   ```

   看 batch size、CP、HSDP、optimizer、scheduler、dataset 如何组装。

5. DPO：

   ```text
   open-instruct/scripts/train/olmo3/7b_instruct_dpo.sh
   open_instruct/dpo_tune_cache.py
   open_instruct/dpo_utils.py
   open_instruct/padding_free_collator.py
   ```

   看 preference pair、reference cache、DPO loss、metric。

6. RL：

   ```text
   open-instruct/scripts/train/olmo3/7b_instruct_rl.sh
   open_instruct/grpo_fast.py
   open_instruct/grpo_utils.py
   open_instruct/data_loader.py
   open_instruct/ground_truth_utils.py
   open_instruct/vllm_utils.py
   ```

   看 Ray、vLLM、reward、learner、weight sync 的闭环。

7. RL-Zero：

   ```text
   open-instruct/scripts/train/olmo3/7b_rlzero_*.sh
   open_instruct/dataset_transformation.py
   open_instruct/ground_truth_utils.py
   ```

   对比它和 Think/Instruct RL 的起点、template、数据、reward 差异。

## 10. 一张总流程图

```text
Base / LC checkpoint from OLMo-core
  |
  |  SFT data prep in open-instruct
  |    dataset_mixer_list
  |      -> get_cached_dataset_tulu()
  |      -> sft_tulu_tokenize_and_truncate_v1
  |      -> convert_hf_to_numpy_sft()
  |      -> token_ids_part_*.npy + labels_mask_part_*.npy + tokenizer/
  |
  |  SFT training in OLMo-core
  |      -> Olmo-3-7B-SFT.py / Olmo-3-32B-SFT.py
  |      -> NumpyPackedFSLDatasetConfig
  |      -> TransformerTrainModuleConfig
  |      -> Trainer.fit()
  |
  +-- Think SFT checkpoint
  |     |
  |     | DPO in open-instruct
  |     |   -> dpo_tune_cache.py
  |     |   -> preference pairs
  |     |   -> reference logprob cache
  |     |   -> dpo_utils.compute_loss()
  |     |
  |     +-- Think DPO checkpoint
  |           |
  |           | RL in open-instruct
  |           |   -> grpo_fast.py
  |           |   -> Ray + vLLM rollout
  |           |   -> verifier rewards
  |           |   -> grpo_utils.compute_grpo_loss()
  |           |
  |           +-- Think RL checkpoint
  |
  +-- Instruct SFT checkpoint
  |     |
  |     +-- Instruct DPO checkpoint
  |           |
  |           +-- Instruct RL checkpoint
  |
  +-- RL-Zero
        |
        -> base model directly
        -> rlzero data/template/reward
        -> grpo_fast.py
        -> RL-Zero Math/Code/IF/General/Mix checkpoints
```

## 11. 调试和复现时的检查清单

### 11.1 SFT

- `dataset_path` 是否包含 `token_ids_part_*.npy`、`labels_mask_part_*.npy`、`tokenizer/`。
- tokenization 的 `max_seq_length` 是否等于训练的 `--seq_len`。
- tokenizer 是否和模型 vocab size、special tokens 匹配。
- chat template 是否只在对话末尾产生一个 EOS，避免文档边界混乱。
- `labels_mask` 是否只让 assistant response 参与 loss。
- 长上下文时 `cp_degree` 是否被正确推导。

### 11.2 DPO

- `model_name_or_path` 是否是 SFT checkpoint，而不是 base checkpoint。
- `tokenizer_name` 和 `chat_template_name` 是否和 SFT/eval 约定一致。
- `max_seq_length` 是否足够覆盖 chosen/rejected。
- preference dataset 是否真的包含 chosen/rejected，且经过过滤。
- reference logprob cache 是否因数据或 tokenizer 变化而失效。
- `loss_type` 是否为预期的 `dpo_norm`。

### 11.3 RL

- prompt dataset 的 `ground_truth`、`messages`、reward 所需字段是否存在。
- `response_length`、`pack_length`、`max_prompt_token_length` 三者是否匹配。
- vLLM engine 数量和 learner GPU 数量是否符合节点资源。
- 代码任务的 `code_api_url` 是否可用。
- LLM judge endpoint 是否可用，timeout 是否足够。
- `mask_truncated_completions` 是否符合任务预期。
- checkpoint state frequency 是否足够支持抢占恢复。

### 11.4 RL-Zero

- 起点是否真的是 base checkpoint。
- template 是否使用 `olmo_thinker_rlzero` 或 code 专用 template。
- reward 是否可验证，避免只靠开放式文本偏好。
- 输出格式要求是否和 verifier 一致，例如 `Answer:` 或 code block。

## 12. 关键结论

OLMo3 post-training 的核心不是单个训练脚本，而是一套跨仓库流水线：

- **SFT**：open-instruct 准备数据，OLMo-core 高效训练。
- **DPO**：open-instruct 读取 preference pairs，缓存 reference logprobs，用 DPO/DPO-normalized loss 更新 SFT checkpoint。
- **RL**：open-instruct 用 Ray + vLLM 生成 rollout，用 verifier/LLM judge/code executor 打 reward，用 GRPO/DAPO 风格 objective 更新 policy。
- **RL-Zero**：跳过 SFT/DPO，从 base 直接进入 RLVR，但需要专门的数据、template 和 reward 设计。
- **Tokenizer/chat template**：贯穿所有阶段，是复现 OLMo3 post-training 时最需要严格核对的工程对象。

如果把 Base 训练理解成“如何得到一个强语言模型”，那么 post-training 要理解成“如何把同一个 base checkpoint 沿着不同数据、template、preference、reward 路径塑造成 Think、Instruct、RL-Zero 等不同行为形态”。
