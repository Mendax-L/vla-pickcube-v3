# VLA 调度实验数据与结果接口 v4.1

本协议确定单机四张 RTX 6000D 的正式实验。以仓库 vla-rl/ 为当前目录。训练数据、检查点和测试结果均在服务器生成或读取。已有的离散事件仿真和早期 CPU 原型测试是方法验证，不能当作本协议的实测。

## 负载与阶段分流

[POLICY.md](POLICY.md) 说明两种参考负载及其边界。第 1–3 节数据准备和第 5 节独立评估共用。第 4 节和第 6–8 节涉及回放、UTD、欠额与 1792 次更新的内容限于 SAC。主算法初值为空。使用 [agent.md](agent.md) 的 v4 命令。第三、四层专用目录见第 10 节。时间图见 [TIMELINE.md](TIMELINE.md)。

## 1. 数据和权重从哪里来

| 名称 | 唯一来源或生成方式 | 用途 |
|---|---|---|
| PickCube 专家示范 | [haosulab/ManiSkill_Demonstrations 的 demos/PickCube-v1.zip](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/blob/main/demos/PickCube-v1.zip)，约 36.6 MB | 仅用于训练和检验基础策略。原包已附在 data/，不需要真实机器人采集。 |
| 视觉语言骨干 | [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)，含模型、processor 和 tokenizer | 用该预训练 VLM 初始化 LeRobot SmolVLA，按 Panda 任务训练动作专家；首次用时需有模型缓存或服务器可下载。记录模型 commit。 |
| 基础策略 | 本项目示范监督训练的 pretrained_model 目录 | 一次训练、全实验共用，在线阶段冻结。无须另下 SO100 或 LIBERO 数据。 |
| 在线转移 | ManiSkill 3 运行 PickCube-v1 时实时产生 | PPO 在本轮内使用，SAC 每次实验重建空回放池。两支都不导入离线示范。 |
| 评估场景 | 按固定环境种子重置，不读示范 | 20 个选模回合、100 个最终测试回合。两者与离线留出集用途不同。 |

### 唯一的数据版本

压缩包 SHA-256 为 `b2d4afb30fa309755862b98c342e6ee18918253c93f3bbac16ed6670748f26d8`。只读包中以下两项，不加载随包分发的其他控制器或 PPO 权重。

```text
PickCube-v1/rl/trajectory.none.pd_joint_delta_pos.physx_cuda.h5
PickCube-v1/rl/trajectory.none.pd_joint_delta_pos.physx_cuda.json
```

官方 JSON 标明由稠密奖励 PPO 策略生成，环境为 PickCube-v1，控制为 pd_joint_delta_pos。当前版本有 997 条标为成功的轨迹，原始 episode_id 不连续。数据包哈希、文件目录、JSON 中的任务、轨迹数、标记与种子已核对。H5 张量、渲染结果、训练和硬件性能由服务器核验。

## 2. 固定仿真环境

| 参数 | 固定值 |
|---|---|
| 模拟器 | ManiSkill 3，SAPIEN 渲染，PhysX CUDA 物理仿真，固定实际安装版本及 Git commit |
| 任务 | PickCube-v1，Franka Panda，抓起方块并送到随机目标位置；不在同时改任务或换机器人时比较调度效果 |
| 输入 | base_camera 单视角 128×128 RGB、Panda 9 维 qpos、固定英语指令 |
| 指令 | Pick up the cube and move it to the goal. |
| 控制 | 20 Hz，pd_joint_delta_pos，7 维关节增量加 1 维夹爪指令；每次只执行动作块第一个动作 |
| 奖励 | normalized_dense。首次 success、终止、截断或 50 步时结束评估回合 |
| 判定 | 以环境 info["success"] 为准。Panda 默认目标距离不大于 0.025 m 且机械臂满足静止条件。不能以抓起或奖励阈值替代。 |

环境依据见 [PickCube 源码](https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/pick_cube.py)、[数据格式](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/demos.html)和[轨迹重放](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/replay.html)。本项目选择教学验证用的单任务固定指令；不能据此论证语言泛化能力。

## 3. 原始轨迹到基础策略

所有命令只在服务器执行。环境需有兼容的 PyTorch、LeRobot SmolVLA、ManiSkill 3、SAPIEN、Vulkan、h5py、NumPy。不要修改原工程的全局 Python 环境。首次重放前留出 RGB 和数据转换所需磁盘空间，不能只按原始包大小估计。以下命令从项目根目录启动，已有产物使用新运行目录，不覆盖。

```bash
set -euo pipefail
mkdir -p data runs
if [ ! -f data/PickCube-v1.zip ]; then
  curl -fL --retry 3 https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/resolve/main/demos/PickCube-v1.zip -o data/PickCube-v1.zip
fi
python prepare_pickcube.py extract
python -m mani_skill.trajectory.replay_trajectory --traj-path data/raw/trajectory.none.pd_joint_delta_pos.physx_cuda.h5 --obs-mode rgb --save-traj --use-env-states --num-envs 1
python prepare_pickcube.py convert --replayed data/raw/trajectory.rgb.pd_joint_delta_pos.physx_cuda.h5
```

重放沿用原始关节增量控制，不做绝对位置到增量的二次转换。先检查源 H5 是否含 env_states 和当前版本的重放参数，确认输出实际文件名、设备及相机。若版本改变环境状态字段、seed 或命名，先做无损字段适配并记录，不按顺序猜测映射。脚本严格检查轨迹完整性。若重放丢失轨迹，保留差异清单，修复重放或版本问题，不静默补样本。抽查开头、中间、结束帧及动作对应关系。

**划分规则**　以十进制 episode_seed 拼接在字符串 pickcube-v1: 后，按其 UTF-8 字节的 SHA-256 十六进制升序排列。前 897 回合用于监督训练，后 100 回合仅用于离线动作误差诊断。根据源 seed 关联重放轨迹，禁止逐帧随机拆分、使用验证集统计量训练或把离线留出集当在线测试。输出 data/lerobot/train/、data/lerobot/val/ 和 data/lerobot/split.csv。split.csv 字段为 split,index,episode_seed,source_key,replay_key,steps。

### 轨迹数据接口

每回合 T 为真实动作数，最后一张画面只表示终点。第 t 帧的观测和第 t 个动作配对。

| 重放 H5 的 traj_ID 下 | 类型和形状 | LeRobot 字段 | 说明 |
|---|---|---|---|
| obs/sensor_data/base_camera/rgb | uint8 [T+1,128,128,3] | observation.images.camera1 | 保存 RGB HWC。策略输入时转为 CHW、除以 255，按检查点处理器做后续变换 |
| obs/agent/qpos | float32 [T+1,9] | observation.state | 7 个机械臂关节及两个夹爪关节 |
| actions | float32 [T,8] | action | 归一化到 [−1,1]，与原始动作顺序及数值一致 |
| 固定指令 | string | task | 全部使用同一条指令 |

### 训练接口

```bash
lerobot-train --policy.type=smolvla --policy.vlm_model_name=HuggingFaceTB/SmolVLM2-500M-Video-Instruct --policy.load_vlm_weights=true --policy.device=cuda --policy.push_to_hub=false --dataset.repo_id=local/pickcube_train --dataset.root="$PWD/data/lerobot/train" --output_dir="$PWD/runs/sft" --steps=5000 --batch_size=16 --seed=42 --save_freq=1000
```

先用 lerobot-train --help 核对本机版本，只适配参数名称，确认已加载预训练 VLM 和任务匹配的状态/动作投影。5000 步是固定的首次 SFT 预算，不是已证明足够的训练量。每 1000 步保存一次。在固定 20 回合验证集上选择成功率最高的 checkpoint，平局取较早的步数。记录各点成功数与实际训练预算。离线留出集仅做无梯度单步动作 MAE 检查，使用训练集统计量，先反归一化；按有效时间步和 8 个动作分量取绝对误差均值。若所有候选在线验证成功数均为 0，优先查任务和动作映射，未修复前只报告系统诊断，不宣称策略有效。

CKPT 是被选中的 pretrained_model 目录，包含 config.json、模型 safetensors、policy_preprocessor.json、policy_postprocessor.json 及它们引用的状态文件。须有单目、状态 9 维、输出 8 维、单步观测配置。模型目录须能在不依赖随包 PPO 文件的情况下加载。部署前固定路径、revision 和校验值。不得将未适配的通用或异构机械臂检查点用于正式对照。

## 4. SAC 分支的在线训练数据流

回放池容量为 100000 条，CPU 内存均匀有放回采样。图像仅在采集时用于基础动作和特征生成；默认不持久化 RGB 视频，也不把整段原始 RGB 写入回放。每条转移的实际接口如下，B 为训练批量 64。

| 顺序 | 变量 | 张量 | 内容 |
|---|---|---|---|
| 1 | s | float32 [B,65] | qpos 9 + RGB 的 4×4×3 平均池化特征 48 + 基础动作 8 |
| 2 | z | float32 [B,8] | 单位残差；环境执行 clip(基础动作 + 0.25z, −1, 1) |
| 3 | reward | float32 [B,1] | 单步环境奖励 |
| 4 | next_s | float32 [B,65] | 下一状态，终止时保留重置之前的帧 |
| 5–6 | terminated、truncated | bool [B,1] 各一项 | 真实终止关闭自举，单纯超时保留自举 |
| 7 | version | int64 [B,1] | 行为残差策略发布版本 |

每个正式闭环运行从相同冻结检查点和空回放池开始，采集 8192 条有效转移（所有环境合计），含预热 1024 条。新增 4 条后允许 1 次全局更新，总计 1792 次，末尾清空更新欠额。先固定 16 个环境，整批、两组串行、两组流水三种时序对照；再比较分卡、环境总数、分组数量和欠额阈值。GPU 布局、正式命令和诊断步骤见 agent.md。各方法必须保留相同工作量；纯采集对照为 0 次更新。

## 5. 验证和最终测试

```bash
python evaluate_pickcube.py runs/val/step1000 --checkpoint "$CANDIDATE" --base-only --validation
python evaluate_pickcube.py runs/test/base --checkpoint "$CKPT" --base-only
python evaluate_pickcube.py runs/test/selected-101 --checkpoint "$CKPT" --eval-actor "$ACTOR_PT"
```

第一条对每个候选使用新目录。验证种子为 1000000–1000019，选模完成后锁定 CKPT。最终测试仅在锁定候选后使用 2000000–2000099 的 100 个完整回合。每种方法每个复测种子使用独立的 ACTOR_PT，指向该运行保存的 actor.pt。同检查点、同环境、同场景种子逐回合配对；检查初始观测哈希差异。记录成功数/100、Wilson 95% 区间、平均奖励和步数。按训练种子分别报告，不把相同场景重复测量当成更多独立样本。

## 6. 结果回传接口

以下是服务器保留的源文件。用户只需回传第 7 节生成的 results.txt。runs 下目录与命令保持一致。除特别标记外，CSV 采用 UTF-8、首行为字段名，计时单位为秒，*_ms 为毫秒，比例在 [0,1] 内，*_pct 为百分数。

| 相对路径 | 谁生成 | 必须包含 |
|---|---|---|
| data/lerobot/split.csv | prepare_pickcube.py | 997 行，训练与验证种子互斥 |
| runs/manifest.json | 服务器 Agent 按 manifest.template.json 填写 | 软硬件版本、作业可见 GPU、模型 revision、数据与权重校验值、SFT 选择理由、失败或排除项 |
| runs/val/<step>/ | evaluate_pickcube.py | 每个候选的 config.json、episodes.csv、summary.json |
| runs/{rollout,closed,matrix,tune}/ | study.py | protocol.json、measurements.csv、selected.json、rates-*.json、comparison.json，tune 另含各搜索方法查询记录 |
| 上述目录/<tag>/ | train.py | config.json、summary.json、trace.csv、timeline.csv；保留 tag 到真实布局与训练种子的映射 |
| runs/matrix/profile_plan.json | profile_plan.py | 校准种子、验证种子、预测与实测时间、选择误差 |
| runs/test/<policy-seed>/ | evaluate_pickcube.py | config.json、episodes.csv、summary.json |
| runs/<阶段>/gpu.csv、runs/<阶段>/windows.csv | telemetry.py 自动采集 | 每秒记录设备与显存，按 UTC 时间对应各次运行，详见下方。不可用则在 manifest 中写具体缺失原因 |

**关键字段**　measurements.csv 以 tag 和 seed 定位一行。layout 按仿真、推理、训练顺序编码，groups、pipeline、envs、limit 标识策略。transitions、updates、seconds、rate、updates_s 是总量与应用内吞吐。process_s 含启动和退出。host_overlap 是主机计时区间重叠比例，不能表述为 GPU 核函数利用率。trace.csv 最后一个 pending 应为 0。timeline.csv 通过 cycle,group,stage,start_s,end_s,batch,version,done_count 重建事件区间。episodes.csv 用 seed 和 initial_sha256 对齐，再统计 success、steps、reward、terminated、truncated、hit_horizon。

**硬件采集约定**　gpu.csv 使用 timestamp_utc,gpu_uuid,utilization_pct,memory_used_mib,memory_total_mib,power_w；windows.csv 使用 stage,tag,start_utc,end_utc,exit_code。两个文件均使用 UTC ISO 8601。不要将多个实验的样本混算，报告低于一秒的区间覆盖不足。Nsight 轨道若另测，仅交汇总和诊断说明，不混入正常计时。

**不需要回传**　原始 ZIP、H5、视频、模型权重、缓存、回放池、密钥和带私人目录的全量配置。回传前保留配置中的必要参数，对用户名、绝对路径和令牌脱敏。日志只能证明已实际完成的层级，未跑的阶段标为未执行。

## 7. 自动计时与单文件交付

在服务器上执行 study.py 前，通过 nvidia-smi -L 和作业分配记录核对四张卡。保持 CUDA_VISIBLE_DEVICES 不变，设置 VLA_GPU_UUIDS 为实际分配的四个完整 GPU UUID，以逗号分隔。不能把共享机器上的全部卡都填入。各阶段的 telemetry.py 在作业子进程启动和结束时写入 windows.csv，并在运行中约每秒记录一次 gpu.csv。时间窗口覆盖进程启动、加载、采集、更新和退出，不等同于应用内 seconds。若设备不可见或未设置 UUID，监控错误记入 monitor_errors.csv，训练数据仍会保留。

运行结束后，确认 runs/manifest.json 已填写，按 [agent.md](agent.md) 第 5 节导出并校验。

```bash
python results_txt.py
python results_txt.py check results.txt
```

唯一回传文件为项目根目录的 **results.txt**。这是一个带 SHA-256 校验的 UTF-8 文本。它保留每个训练种子的计量结果、验证映射和诊断窗口。缺测和失败保留告警。接收端使用 `python results_txt.py rebuild results.txt --out recovered` 重建表格、图和附录，详见 [RESULTS.md](RESULTS.md)。服务器保留原始记录。旧版 export_results.py 仅供服务器内部另行归档。

## 8. 硬件数据与图表接口 v4.1

硬件对照沿用前 7 节的任务、模型和交付规则。以下相对路径都从 runs 开始。正式运行的完整主键是阶段目录和 tag。跨配置比较用相同 seed，跨监控流按 UTC 时间与 GPU UUID 对齐。不得按 CSV 行号匹配。实验命令和异常处理见 [HARDWARE.md](HARDWARE.md)。

| 文件 | 数据定义 | 看板使用方式 |
|---|---|---|
| hardware/topology.json | devices 包含 logical、uuid、nvidia_smi_index、pci_bus_id、idle、h2d_load、nvlink_status。peer_access、topo_m、p2p_pcie、p2p_nvlink 按逻辑编号排列 | 设备身份、NUMA、协商速率及四卡矩阵。NVLink 命令失败保留为未知 |
| hardware/transfers.csv | direction、src、dst、host_memory、payload、copies、bytes、can_access_peer、median_us、p95_us、GB_s、status | 每个有向卡对和主机路径分别统计。GB/s 为十进制。失败值不补零 |
| 每阶段 measurements.csv | 在第 6 节基础上增加 diagnose、image_transfer、gpu_order、app_start_utc、app_end_utc。0123 为字符串 | 设备曲线只取应用活动窗口。windows.csv 为包含启动和退出的外层窗口 |
| 每次运行 memory.json | process_devices 数组按 pid、role、group、device 和 uuid 关联，记录 total_bytes、allocated_bytes、reserved_bytes、peak_allocated_bytes、peak_reserved_bytes | 分进程展示 PyTorch 分配器峰值，单独展示 gpu.csv 整卡采样峰值 |
| 每次运行 host_info.json、host_process.csv | Linux 进程树的可见性与采样状态。timestamp_utc、pid、start_ticks、cpu_core_pct、rss_kib、threads、cpus_allowed、mems_allowed 等 | 单个逻辑核为 100%，进程百分数之和除以 100 得到占用逻辑核数 |
| 每次运行 host_threads.csv | 以 pid、tid、start_ticks 识别线程，记录 cpu_core_pct、last_cpu、voluntary_switches_total、involuntary_switches_total 等 | 取最忙线程，按线程计数作差除以时差，再汇总每秒切换次数 |
| 每次运行 host_cgroup.csv | level、quota_cores、cpus_effective、delta_periods、delta_throttled_periods、delta_throttled_us、memory_current_bytes、anon_numa_bytes 等 | 曲线显示 level=0 的限流周期比例。分母为零时缺测。父级单独检查，不跨层相加 |
| diagnostic/运行名/costs.csv | phase、pid、device、start_s、end_s、elapsed_ms、payload_bytes、items、cycle、group | 主机事件时长按阶段与设备分组。P95 取排序后第一项满足累计比例至少 95% 的值。样本处理速度用总 items 除以总服务秒数 |
| preflight/候选名/headroom.json | point、status、minimum_free_mib、cards。各卡记录 peak_used_mib、min_free_mib、samples、app_samples、max_gap_s | 计入启动在内的进程窗口，用于搜索前核查，不用于排名 |
| tune/excluded.json | 由 --exclude 接收并冻结的配置列表，每项为 [layout,K,E,H] | 排除原因、阈值与证据写入 manifest.json。缺少采样不自动判失败 |
| dashboard.html | 由 build_dashboard.py 汇总生成的单文件网页，使用内嵌数据和 SVG | 断网可读。接收端按相同模板重建基于摘要的看板 |

各硬件阶段固定使用下列目录名。diagnostic 是 io 的同步短跑，512 条经验、预热 128、96 次更新，仅用于耗时分解。io 是图像格式对照，topology 是物理卡序对照，cpu_small 与 cpu_full 分别在同一 NUMA 节点的两个许可核集合上运行 closed。后四个目录都用正式闭环工作量。运行选择按 measurements.csv，配对比较由 protocol.json 与 rates-*.json 重建，以保留不同方法复用同一候选的映射。

诊断事件按应用起点计时，早于起点为负值。cycle=-1 可表示初始化或首帧，group=-1 表示跨组操作。payload_bytes 记录该调用显式张量的有效载荷，不包括协议开销、实际 PCIe 重传或全部 GPU 内部通信。多个进程和线程区间可能重叠。主机重叠、线程切换、参数发布、GPU 上下文切换和角色迁移分别解释。未采集的项目留空。

看板抽取中间连续最多 80 个主机事件、最多 200 个资源时间点和 250 个回放进度点。统计量使用完整可用样本，主机和设备相差至多 0.6 秒时可在图中对齐。正式图表要注明机器、任务、角色布局、卡序、种子、时间窗口、样本量与单位。缺少监控、单个样本或短窗口时回到原表核查，不插补性能结论。

```bash
python build_dashboard.py runs
python results_txt.py check results.txt
```

上述采样上限适用于服务器看板。TXT 使用逻辑设备别名、局部进程序号和更短的代表窗口。回传前检查自由文本字段。


## 9. 策略分支与调度图表

- runs/manifest.json 在执行前记录 rl.selected_workloads、rl.selection_basis、实际可训练参数、允许版本差与 planned_stages。数据未确认时保留 null 或空数组。纯采集命名为 rollout。SAC 的阶段沿用第 6–8 节，PPO 相应使用 ppo_diagnostic、ppo_closed、ppo_matrix、ppo_tune、ppo_io、ppo_topology、ppo_cpu_small、ppo_cpu_full。按实际计划选填。没有运行的另一支不纳入排名。
- 每次运行的 config.json、summary.json、measurements.csv 记录 algorithm。后两者给出 policy_regime。SAC 训练用 off_policy，PPO 用 on_policy，纯采集用 inference_only。PPO 不使用 trace.csv。其 rounds.csv 字段为 round、behavior_version、published_version、transitions、total_transitions、updates、total_updates、episodes、successes、reward_sum、collect_s、sim_wait_s、gae_s、update_s、sync_s、round_s、pi_loss、value_loss、approx_kl、clip_fraction。sim_wait_s 已含在 collect_s 内。
- PPO 缓冲区按 [T,E] 保存 state、潜在残差、旧对数概率、旧价值、奖励、terminated、truncated、重置前 next_state。真正终止不自举，超时使用末帧价值。两种结束均切断跨回合的 GAE。默认每轮 16 个环境各 32 步，在同一轮内随机排列 4 次，每次 8 个小批次。每轮行为版本 v 发布为 v+1，最后一轮更新与发布计入总时间。诊断 1 轮，正式 16 轮。
- 第二层匹配搜索清单按 [layout,K,schedule] 编码，见 agent.md。预检的 matched_point 与硬件手册中扩展搜索使用的 point 字段不同。两种搜索在独立目录进行。PPO 没有回放欠额约束，不使用 profile_plan.py。
- 诊断导出额外提供 chart/events.csv、chart/flows.csv、chart/schedule.svg。每个事件只关联已知设备和时间，跨进程数据交接与执行依赖分别标注。正式计时可按主机时间线独立输出。表头、单位、筛选和重画命令见 TIMELINE.md。


## 10. 第三、四层实验记录

新批次按 [FAST.md](FAST.md) 组织。静态阶段另有 runs/static-分支.json 私有批次指纹和 opt_分支/locked.json 锁定清单。若 study.json 的 sources 中存在该标签，其实际 actor、原始记录、功率和窗口须从引用阶段查找，tune 与 matrix 的 GPU 监控在阶段根目录。第二层复测也直接引用矩阵的同种子记录。

两个新阶段沿用第 1–5 节的数据、模型、任务和独立评测种子。无需另选数据集。每个阶段的配置先在 manifest 登记，写明阈值、CPU 核数依据、卡序选择和变更。hardware.runtime_role_migration 在仅固定角色时填 false，启用第四层时填 "resident_helper"。保留上次实验编号、代码版本与差异，不能混用互不兼容的测量。

| 相对 runs 的路径 | 生产者与用途 |
|---|---|
| opt_ppo、opt_sac 及可选 _r43 等后缀 | 第三层，每个筛选种子一个目录。默认种子 42 无后缀 |
| dyn_ppo、dyn_sac | 第四层，场景与策略写入 tag。独立于第三层的赢家 |
| 阶段/study.json | opt_study.py 逐次原子写入。含训练参数、搜索与复测映射、实际运行、失败、硬件与在线决策。complete 只表示计划已执行完毕 |
| 阶段/protocol.json | 仅服务器保留。续跑时比对代码、检查点标识、设备和链路校准摘要 |
| 阶段/telemetry/标签/ | gpu.csv、windows.csv、train.log，动态运行另有 rolling.json，测量错误留 measurement_error.txt |
| 阶段/标签/ | config.json、summary.json、timeline.csv、CPU 采样、actor.pt，PPO 有 rounds.csv，SAC 有 trace.csv，第四层另有 decisions.csv |
| test/阶段-标签/ | 每个合格的唯一复测权重一份独立评估，冻结基线放在 test/base |

仪表板使用 `python fast_study.py view`。原始数据缺失时不得倒推全程事件。字段、计量与回传见 [RESULTS.md](RESULTS.md)，算法和窗口条件见 [SEARCH.md](SEARCH.md) 与 [ROLLING.md](ROLLING.md)。
