# 四卡 VLA 强化学习的硬件诊断与对照实验

本手册补充 [AGENTS.md](AGENTS.md) 和 [DATA_CONTRACT.md](DATA_CONTRACT.md)。所有命令均在分到四张整卡的同一台 Linux 服务器上执行，工作目录为本项目根目录，示例使用 Bash。只做 PickCube-v1 仿真。先确定每张卡能容纳哪些角色，再找出限制闭环吞吐的环节，最后在可行集合内搜索调度参数。

## v4 的负载约定

先按 [POLICY.md](POLICY.md) 和 [agent.md](agent.md) 核对实际任务。本文的回放路径、欠额、发布频次、预热及命令示例具体针对 SAC。硬件探测、CPU 采样、时钟和链路方法两支通用。若选择 PPO，io、topology、cpu_small、cpu_full 对应目录均加 ppo_ 前缀，保留每条命令的 stage，改为 --algorithm ppo --rollout-size 512 --epochs 4，去掉 --warmup 与 --limit。每个正式运行 512 次联合优化。对照使用同样的全局批量与 16 个环境。

同步 PPO 每批上传 65 维状态、8 维潜在动作、旧对数概率、优势、回报共 76 个 FP32 值，64 条为 19 KiB。监测 ppo_gae、ppo_minibatch_cpu、ppo_batch_h2d、ppo_forward_backward_step、ppo_snapshot_d2h、ppo_install_cpu。原有链路探针中的 replay_B64 是 SAC 参照，PPO 载荷从自身诊断日志读取。重画见 [TIMELINE.md](TIMELINE.md)。

## 一、执行顺序与比较对象

| 顺序 | 要回答的问题 | 操作与产物 |
|---|---|---|
| 1 | 当前作业究竟能用哪些资源？ | 按 AGENTS 完成环境检查，空闲时采集 `runs/hardware`，记录 CPU 配额和拓扑 |
| 2 | 模型、相机、动作和更新次数是否正确？ | 按数据协议确定唯一的 `CKPT`，做单卡和四卡冒烟，再运行 `runs/diagnostic` |
| 3 | 拆组和流水各带来什么变化？ | 按 AGENTS 执行 `rollout`、`closed`、`placement` 及成本预测 |
| 4 | 瓶颈来自传输、卡位还是 CPU 供给？ | 分别运行 `io`、`topology`、`cpu_small` 与 `cpu_full`，每次仅改变指定因素 |
| 5 | 满足资源约束时哪种配置最好？ | 预检、冻结排除清单，执行 `tune` |
| 6 | 约束和切换开销改变了什么？ | 按 agent.md 进行第三、四层、独立测试与 TXT 校验 |

各次运行使用新目录。不要与监督训练、数据重放、链路探测或其他试验并发。每条 `study.py` 命令可先追加 `--plan` 查看启动次数上限。它只检查参数和计划，不能验证显存。记录未完成的阶段、错误与消耗，不能用已有演示数据补缺。

## 二、先确定设备身份与真实传输路径

保留调度器给出的 `CUDA_VISIBLE_DEVICES`。不要在容器内根据宿主机编号重排可见设备。把下面命令的环境信息和资源约束记入 `runs/manifest.json`。

```bash
taskset -pc $$
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
python probe_links.py runs/hardware
```

确认探测程序退出成功，按 `topology.json` 中每个 `devices[].logical` 对应的 `uuid`、`pci_bus_id` 和 `nvidia_smi_index` 核对任务分配。以下命令按逻辑卡号设置监控范围，每个新 Shell 或新作业都须重新核实。换节点或换卡后重测并分开归档。

```bash
VLA_GPU_UUIDS=$(python - <<'PY'
import json
with open("runs/hardware/topology.json") as f:
    cards = sorted(json.load(f)["devices"], key=lambda d: d["logical"])
assert [d["logical"] for d in cards] == list(range(4))
assert len({d["uuid"] for d in cards}) == 4
print(",".join(d["uuid"] for d in cards))
PY
)
export VLA_GPU_UUIDS
printf '%s\n' "$VLA_GPU_UUIDS"
```

**按三类证据判断互联。**

1. 先看物理路径。比较 `idle` 和 `h2d_load` 下的 PCIe 当前代际、速率、通道宽度及上限。空闲时可能降速，短时负载读数也可能错过升速。检查 `sysfs.numa_node` 和 `local_cpulist`。节点为 `-1` 或空值时标为未知。`topo_m.matrix` 中 PIX、PXB 表示穿越的 PCIe 桥路径，PHB 经过主机桥，NODE 与 SYS 涉及同一 NUMA 节点内或跨节点互联，NV 后的数字表示聚合的 NVLink 链路数。以本机驱动图例为准。
2. 再看访问能力。`nvlink_capabilities`、`nvlink_status` 分别提供能力和链路状态，结合 `p2p_nvlink`、`p2p_pcie` 和 `peer_access[i][j]` 从两个方向核查。没有活动 NVLink 时仍可能存在 PCIe 直接访问。驱动命令不支持、权限受限或解析失败时保留错误，填写未知。不能用显卡名称推断任意两卡的实际路径。
3. 最后看特定负载。`transfers.csv` 覆盖每张卡的 H2D、D2H，区分页锁定和普通主存，另测 12 个有向 D2D 卡对。默认共 28 条路线 × 7 种载荷。过滤 `status=ok` 并列出失败行。默认预热 5 次、计时 25 次，记录 `median_us`、`p95_us` 和 `GB_s`。计时含复制提交和端点同步。64 MiB 大块测试用于观察持续传输能力，小块优先比较微秒延迟。D2D 的 `copy_` 可以经主存中转，成功只证明复制完成。实际通信走向需用训练轨迹复核。

这些测试逐条路线独立执行，不能直接推断同时收发、同一 PCIe 上游链路争用、跨 NUMA 页访问或真实数据预处理的成本。页锁定与打包结果仅供判断优化潜力。

## 三、从一条经验追踪到一次更新

基础策略是冻结的 SmolVLA。训练对象为 SAC 残差网络。三位布局数字依次表示仿真、推理和学习器卡数。相同卡数仍可能对应完全不同的数据路径。

| 环节 | 实际计算和流转 | 诊断中首先检查的阶段 |
|---|---|---|
| 仿真与渲染 | CPU 发动作，子进程传入仿真卡，PhysX 推进且 SAPIEN 渲染。关节、RGB 和结果回主存，经进程管道返回 | `sim_step_input_h2d`、`sim_physics_render`、`sim_observation_d2h`、`ipc_observation_send`、`ipc_wait`、`ipc_recv_unpickle` |
| 视觉动作推理 | CPU 做图像特征，图像和关节上传推理卡，取预测动作块首步，后处理后回主存 | `cpu_image_features`、`vla_rgb_h2d`、`vla_resize_normalize`、`vla_processor_reset`、`vla_forward`、`vla_postprocess_d2h` |
| 残差与队列 | CPU 拼接状态、采样残差、合成动作。采集线程通过容量为 2 的队列交付经验 | `cpu_residual`、`queue_put`、`queue_get` |
| 回放与训练 | CPU 环形池写入、均匀有放回采样。学习卡接收批次，更新双 Q、策略和目标网络 | `replay_insert`、`replay_sample`、`sac_batch_h2d`、`sac_critic`、`sac_actor`、`sac_target_and_loss_readback` |
| 策略发布 | 每 8 次更新生成一份 CPU 策略快照，采集端在下轮使用可见的最新版本 | `policy_snapshot`、`policy_install_cpu`、`trace.csv` 的策略版本差 |

**可手算的载荷。** E=16 时，一轮单视角 RGB 原图共 `16 × 128 × 128 × 3 = 786432` 字节。离开仿真卡的 RGB 为 uint8。送往推理卡时若在 CPU 转 FP32，图像载荷为 3 MiB，若以 uint8 上传再在 GPU 转换则为 0.75 MiB。两条路径都保留 CPU 残差特征计算。减少的是这一路上传字节的 75%。总线总流量和闭环时间的降幅需要测量。分组、分卡会增加提交次数，初始观测和部分重置还会增加推理量。按 `costs.csv` 的 `phase` 分别汇总 `payload_bytes`，避免把同一数据的主存、IPC 和 PCIe 流量重复计算。

回放状态为 9 维关节、48 维池化视觉特征和 8 维基础动作。默认环形池每条含两个 65 维状态、8 维残差、奖励、两个布尔标志和一个 int64 版本号。按 FP32 计共 566 字节，容量 10 万条对应 56,600,000 字节张量空间。实际 RSS 还受按需分配、子进程、临时副本和共享页影响。每次更新只上传状态、残差、奖励、下一状态和终止标志。全局批次 64 共 35,648 字节，分五次提交。对比探测中的 `replay_B64_5copies` 与 `replay_B64_packed` 可评估小包提交代价，实际打包还有 CPU 拷贝与拆包成本。

### 短程诊断

完成数据与冒烟检查后执行。确认 `CKPT` 指向通过验证的同一份检查点。

```bash
python study.py io runs/diagnostic --mode vla --algorithm sac --checkpoint "$CKPT" --steps 512 --warmup 128 --repeats 1 --diagnose
```

两臂各应写入 512 条经验、完成 96 次更新且末尾 `pending=0`。逐次查看 `runs/diagnostic/<tag>/costs.csv`。将启动、初始推理、常规推进和重置分开。按设备、组、阶段和实际 `items` 分桶，报告中位数、P95、调用次数。推理可报每批毫秒和每秒样本数，仿真报每秒环境步数，训练报每次全局更新毫秒。不同批量的单次耗时不可直接比较。

`--diagnose` 会在 GPU 阶段末额外同步，记录的墙钟时间包含提交与等待。工作线程、仿真进程与学习器区间可重叠，`ipc_wait` 也可能包含仿真工作。不要将各阶段相加作为总时间。正式排名关闭诊断和 profiler。若需判断 GPU 真正并行，在单独短跑上用获准的 Nsight Systems 记录进程树、CUDA kernel、memcpy、CPU 调度以及可见的 Vulkan 轨迹，核对时间线和设备。无法采集时仅报告主机区间和观测到的设备指标。

## 四、三组硬件对照

主实验遵照 AGENTS 的四级流程。下面三组作为补充。保持任务、动作尺度、E=16、全局 batch=64、UTD=1/4、高水位 H=16、检查点校验值及监控方式一致。正式闭环每次 8192 条经验，含预热 1024 条，共 1792 次更新。记录相同种子下各臂的配对差和离散程度。下列四条正式命令共启动 40 次闭环训练，可按短跑估算机时后分阶段安排。

### A. 上传格式

```bash
python study.py io runs/io --mode vla --algorithm sac --checkpoint "$CKPT" \
  --layout 121 --gpu-order 0123 --envs 16 --steps 8192 --warmup 1024 --repeats 4
```

固定两组流水，比较 fp32 与 uint8。检查输入范围、归一化、任务成功率和重置额外工作量。若短跑显示上传更快，正式吞吐却持平，核查转换是否转移到推理卡、复制是否被其他计算覆盖，以及学习器是否已形成持续积压。

### B. GPU 卡位与互联

以 112 放大双学习卡之间的通信影响。先按 `transfers.csv` 中两个方向的延迟与吞吐、拓扑和访问能力选出候选卡对。尽量保持仿真卡、学习主卡不变，并使替换卡的单卡性能接近。下例仅展示排列语法，按本机证据替换。若卡对接近，预先指定两组排列做对称性检查，记录未观测到明确的路径差异。

```bash
python study.py topology runs/topology --mode vla --algorithm sac --checkpoint "$CKPT" \
  --layout 112 --gpu-order 0123 --compare-order 0321 --image-transfer fp32 \
  --envs 16 --steps 8192 --warmup 1024 --repeats 4
```

`0123` 用卡 0 仿真、1 推理、2 和 3 学习。`0321` 保持仿真卡 0 和学习主卡 2，卡 3 转做推理，卡 1 成为学习副卡。单进程 DataParallel 对相同全局批次做分发、聚合并归并梯度。更换卡对也影响推理卡及其主存路径，因此此实验测量整个布局的净效应。仿真图像本身经 CPU 中转。只有轨迹能支持具体卡间通信归因，不能把全部增益归于 P2P。

### C. CPU 资源与 NUMA

先看短程试验的 `host_cgroup.csv`，按 `level` 分开读取当前组和可见父组的 `quota_cores`，取有限值中的最小值作持续 CPU 时间预算上界。还需与 `cpus_effective`、进程亲和性和任务分配取交集。配额以 CPU 时间计，可为小数。即使能绑定很多核，持续可用算力仍可能受限。

下例在当前作业许可集内选取同一 NUMA 节点，每个物理核只保留一个逻辑 CPU。优先使用仿真卡 0 所在节点，若该节点不足两个可用核则改用许可集中物理核最多的单一节点。对照组用其一半，完整组用同节点全部可选物理核。检查输出与 `lscpu` 一致，确认调度系统允许作业内绑核。若许可集太小、节点信息缺失或不允许绑核，跳过该对照并注明。

```bash
read -r CPU_SMALL CPU_FULL < <(python - <<'PY'
import json, os
from pathlib import Path
from collections import defaultdict
with open("runs/hardware/topology.json") as f:
    sim = next(x for x in json.load(f)["devices"] if x["logical"] == 0)
near = "node" + str(sim["idle"]["sysfs"].get("numa_node"))
nodes = defaultdict(dict)
for cpu in sorted(os.sched_getaffinity(0)):
    p = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    node = next(p.glob("node[0-9]*"), None)
    if node is None:
        continue
    siblings = (p/"topology/thread_siblings_list").read_text().strip()
    nodes[node.name].setdefault(siblings, cpu)
usable = [n for n in nodes if len(nodes[n]) >= 2]
if not usable:
    raise SystemExit("No permitted single-node contrast")
node = near if near in usable else max(usable, key=lambda n: len(nodes[n]))
cores = sorted(nodes[node].values())
for group in (cores[:len(cores)//2], cores):
    print(",".join(map(str, group)), end=" ")
print()
PY
)
printf 'CPU_SMALL=%s CPU_FULL=%s\n' "$CPU_SMALL" "$CPU_FULL"
```

两个变量都有效且不同后执行。若配额低于小组核数，先将小组缩至许可集中的更少物理核，再判断能否形成有效对照。若两组都持续被同一配额限流，只能解释为亲和性测试。两臂的线程环境变量保持一致。

```bash
taskset -c "${CPU_SMALL:?}" python study.py closed runs/cpu_small --mode vla --algorithm sac --checkpoint "$CKPT" \
  --layout 121 --envs 16 --steps 8192 --warmup 1024 --repeats 4
taskset -c "${CPU_FULL:?}" python study.py closed runs/cpu_full --mode vla --algorithm sac --checkpoint "$CKPT" \
  --layout 121 --envs 16 --steps 8192 --warmup 1024 --repeats 4
```

核查各子进程的 `cpus_allowed`。两个目录内分别含 whole、split、pipe，跨目录按相同时序和种子配对。两个目录按先后批次运行，温度和后台负载可能随时间漂移，预算足够时用新目录反向复测。`taskset` 只限制 CPU 调度，不固定内存页归属。要单独验证 NUMA，在作业允许时另做相同核数、相同配额、同一 GPU 排列的近端与远端试验，记录实际 CPU 和内存绑定。若内存绑定不可用，只报告 CPU 位置差异。允许节点列表或匿名页分布不能直接给出跨节点访问带宽。

## 五、读数、约束与调度决策

### 显存与主存

* `<阶段>/gpu.csv` 每秒左右按 UUID 记录整卡显存、利用率和功耗。按 `windows.csv` 查看启动至退出，按 `measurements.csv` 的 `app_start_utc` 至 `app_end_utc` 查看训练区间。分卡列出 `memory_total_mib − max(memory_used_mib)`，取最小余量定位风险卡。整卡采样包含外部 CUDA、图形渲染和其他进程，也可能漏掉短时峰值。报告样本数与最大采样间隔。
* `<阶段>/<tag>/memory.json` 分进程、角色和设备记录 PyTorch 分配器生命周期峰值。`peak_allocated_bytes` 反映活跃张量，`peak_reserved_bytes` 还包括分配器缓存。二者不能相加，不同进程的峰值也不保证同时出现。SAPIEN、Vulkan、驱动上下文等外部分配需结合整卡观测。仿真卡每增加一个组都会多一个仿真进程，增加 K 时先核查此卡。
* `host_process.csv` 查看单进程 RSS 与线程数。共享页会重复出现在多个 RSS 中。`host_cgroup.csv` 记录内存上限、当前量、组历史峰值以及 OOM 计数。分辨 CPU 内存被杀、显存分配失败和共享内存不足，切勿把所有异常归入 GPU OOM。

### 判断瓶颈

| 观察组合 | 下一项验证 |
|---|---|
| 学习器等队列时间长，积压接近零 | 分解仿真、重置、IPC 与推理，检查哪一侧决定采集周期 |
| `pending` 经常触达 H，生产者等待，版本差大 | 比较 `replay_sample`、批次传输、双 Q 与策略训练，检查双卡额外通信 |
| 某线程长期接近 100%，总体 CPU 利用率低 | 按 PID、TID、`start_ticks` 追踪线程，用小组和完整组验证单线程串行段 |
| `delta_throttled_periods / delta_periods` 较高，GPU 有空档 | 在同一 cgroup 层按窗口求增量之和再作比，分母为零则留空。对照配额、`delta_throttled_us` 和后台共享负载 |
| 传输时间增长且链路微基准正常 | 查实际包大小、复制次数、CPU 拼接、内存位置和并发链路争用 |
| GPU 利用率高但闭环吞吐下降 | 比较每批时长、重置开销、每次更新成本和最终排空时间，同时检查是否有其他进程 |

`host_threads.csv` 的 CPU 百分比按一个逻辑核为 100% 计算，进程口径可超过 100%。线程与进程两组指标重复覆盖，不相加。父子 cgroup 也不能相加。首个采样、短命线程、权限受限或 cgroup v1 的缺失字段记为不可测。

### 切换和迁移

1. `whole → split` 同时改变每批规模、进程数、上下文数和 IPC 次数，量到的是拆组总成本。`split → pipe` 在组数不变时观察跨组重叠的净收益。主机计时重叠不能证明 GPU 同时执行。当前只有一条仿真提交路径，组数增加并不产生同一仿真卡上的并行推进。
2. `host_threads.csv` 的主动、被动切换累计值只描述 Linux 线程。对同一线程身份取差并按时间归一。GPU 上下文切换需设备调度轨迹支持。仅见 CUDA 空档时不能分离调度、等待和上下文切换。策略快照和 CPU 安装另计。
3. 前三层在进程启动时固定角色。process_s 减 seconds 包括初始化、保存与退出。第四层让逻辑卡 2 在辅助推理和第二学习设备间切换，保留冻结副本、仿真上下文、回放和学习主状态。显存预留需同时考虑驻留副本与学习临时分配。一次切换的 switch_s 包含相关 GPU 的同步、活动路径变更和再次同步。环境和优化器没有跨卡搬迁。按 [ROLLING.md](ROLLING.md) 核对窗口、屏障、延迟和决策开销。
4. 第三、四层由 [opt_study.py](opt_study.py) 读取四张卡按方向校准的 E16 普通主存复制中位数。用仿真卡的 uint8 D2H 和推理卡对应格式的 H2D 估计图像服务时间。初始编码只计上传，重置额外编码计入。实测秒数包含并行重叠，不能直接减去该估计值。能耗只覆盖应用窗口内四张卡的功率积分，排除 CPU 和启动期。显存取进程全程整卡采样的最小余量，动态另做每窗边界检查。

### SAC 扩展搜索的排除清单（可选，独立于 matched 对照）

在看正式排名前，预先约定每卡最低显存余量、主存约束和失败复核方法。默认搜索点为 `[layout, K, E, H]`，K 取 1、2，E 与 H 各取 8、16、32。K=1 用整批，K>1 用流水。H 是待完成更新数的高水位，与回放容量、交付队列长度不同。对候选用相同权重、图像格式、卡序、batch 和 UTD 做短跑，至少覆盖更新、策略发布和重置。未覆盖的风险单独标记。下面只演示一个候选。4096 MiB 是可调整的预留示例，正式执行前按作业要求统一登记。

```bash
python preflight.py runs/preflight/211-k2-e32-h16 --algorithm sac --checkpoint "$CKPT" \
  --layout 211 --groups 2 --envs 32 --limit 16 --steps 2048 --reserve-mib 4096
```

脚本自动采集从进程启动到退出的整卡占用。每卡在应用窗口至少有 2 个有效样本，外层窗口含首尾的最大采样间隔不超过 2.5 秒，且没有监控报错时，才可能给出 sampled_within_limit。该状态只说明已采到的点满足余量要求。进程异常检查 trial.log。任何卡低于预留则复核竞争进程，采样不足则延长试跑。不要把预检速度用于优化器排序。

只有可复现的资源失败、违反预先登记的余量，或已证实的设备限制才列入排除清单。逐点记录日志、卡号、峰值、原因和复核结果。若 H=16 失败，不能直接推断 H=8、32 同样失败。配置慢、种子不利、监控缺失或一次偶发失败都不足以排除。若公共起点 `["211",1,16,16]` 不可行，先统一更换并记录所有方法的共同起点，再重启整轮比较，当前脚本会拒绝直接排除该点。

将证据支持的排除项存为 `runs/exclude.json`。例如仅在上例确认为不可行时写入 `[["211",2,32,16]]`，全部可行时写入 `[]`。只限 `tune` 使用，所有方法共享可行集和查询预算，预算不得超过剩余点数。以下为独立的 SAC 扩展实验，使用另一个输出目录，另行归档，不混入 9 点匹配对照。

```bash
python study.py tune runs/sac_expanded --grid sac-expanded --mode vla --algorithm sac --checkpoint "$CKPT" \
  --steps 8192 --warmup 1024 --budget 8 --repeats 3 --exclude runs/exclude.json
```

若正式筛选中出现新资源失败，保留失败轮并调查。若需更新可行集，在新目录重启所有方法，单列预检和失败的运行成本。不要只给某种优化方法缩小模型或批次。

## 六、验收与归档

1. 检查阶段日志、`monitor_errors.csv`、`windows.csv` 和每次运行的 `host_info.json`。缺 UUID、越界卡号、初始化失败、Vulkan 设备不匹配、计数失衡或 NaN 时先排查。监控缺失不能解释为零占用。若主机监控不可用，可在新目录统一加 `--no-host-monitor` 复测并披露缺失。若只有同步诊断失败，先查日志与显存，再用同配置关闭诊断定位，无法复现的阶段归因留空。
2. 主结果用 `measurements.csv` 的 `rate = transitions / seconds`，覆盖预热及末尾排空。另报 `process_s` 和 `summary.json` 中预热后的 `transitions_s`，不要混用分母。配对增益为同种子 `100 × (R_test / R_ref − 1)`。同时列 P95 采集时延、每步额外重置推理、版本差、设备显存余量和 CPU 限流。四次重复只支持描述本轮波动，独立成功率测试按数据协议执行。
3. 按 [agent.md](agent.md) 第 5 节在服务器项目根目录执行下列命令，只回传 results.txt。离线打开 `runs/dashboard.html`，返回原始表核查异常。导出前检查脱敏和缺失项，只交付获准的结果，模型、轨迹和原始 profiler 记录留在服务器。

```bash
python build_dashboard.py runs
python results_txt.py
python results_txt.py check results.txt
```

## 七、设备资料与验收边界

如果实机为 RTX PRO 6000D Blackwell Server Edition，按 [HPE 加速卡规格表](https://www.hpe.com/psnow/downloadDoc/NVIDIA%20Accelerators%20for%20HPE%20QuickSpecs-c04123180.pdf?contentDisposition=attachment&deepLink=&form=false&hf=regular&id=c04123180.pdf&isFutureVersion=true&isLinearized=false&originalObjectName=&prelaunchSection=&preview=false&print=&r=&section=&softrollSection=&ver=78#page=16) 的 84 GB GDDR7、PCIe Gen5 ×16 规划。另据 [HPE 服务器支持说明](https://www.hpe.com/psnow/downloadDoc/HPE%20ProLiant%20DL385%20Gen11%20QuickSpecs-a50004300enw.pdf?contentDisposition=attachment&deepLink=&form=false&hf=regular&id=a50004300enw.pdf&isFutureVersion=true&isLinearized=false&originalObjectName=&prelaunchSection=&preview=false&print=&r=&section=&softrollSection=&ver=41#page=67)，标准服务器版不支持双路 NVLink 桥，6000D 沿用相同支持条件。本方案按无 NVLink 规划，实际 SKU、平台拓扑和链路状态以本机证据为准。型号对不上时保留设备原名，禁止把规格值填入测量列。

设备关系和链路信息可参照 [NVIDIA SMI 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。CUDA 设备间 P2P 能力与 PCIe 拓扑需另行确认，见 [NVIDIA GPU 互联诊断](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2326/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。即使允许直接访问，两张卡之间的拷贝也不能代表仿真图像实际走的 CPU 管道路径。
