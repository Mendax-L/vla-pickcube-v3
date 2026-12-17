# 服务器 Agent 执行说明 · PickCube 调度协议 v3

在服务器项目根目录执行。先读 POLICY.md、DATA_CONTRACT.md、HARDWARE.md 和 TIMELINE.md。保留原有权重、数据、调度器分配的 CUDA_VISIBLE_DEVICES 与版本记录。仅做仿真。不要外发模型、原始数据、环境机密或日志。

## 0. 确认研究负载

先检查用户指定的训练配置、实际被优化参数、行为策略版本与样本生命周期。若已有明确算法，按其语义选择分支。未指定时将 PPO 与 SAC 保留为两种可选基准，不选主算法。用户要求完整双基准时分别执行两支，禁止将结果合并排名。若机时只覆盖一支且用户未选，先完成共同准备与纯采集。不得把离线 PPO 示范的来源、存在缓冲区或使用 LeRobot 当成选择依据。

本包的两个训练入口均冻结 SmolVLA、只训练残差策略。若任务为直接更新 VLA、LoRA、其他 RL 算法或纯监督训练，先记录实际工作流。可复用 TIMELINE.md 的事件表，不将本包残差基准改名成真实项目结果。报告中的历史数字及 examples/schedule 下的示意时间不进入 runs。

## 1. 硬件、数据和共同基线

按本包模板创建 runs/manifest.json。先填写 rl.selected_workloads、rl.selection_basis、实际更新对象与 planned_stages。每个阶段使用新目录。先核对四卡为同一节点分配给本作业的设备，检查磁盘、共享内存、CPU 配额、Vulkan、SAPIEN 和 PyTorch 兼容性。用 HARDWARE.md 第二节探测并按 UUID 设置监控范围，避免与其他测速并发。

```bash
python -m unittest test test_rl test_pipeline test_study test_evalpick test_hardware test_ppo test_policy_trace
python probe_links.py runs/hardware
python train.py runs/physics --mode mani-zero --single --envs 4 --warmup 64 --steps 256
```

同一目录不重复运行链路探测。零动作仅验证接口。按 DATA_CONTRACT.md 第 1–3 节核对原始压缩包和 seed，恢复 RGB 观测，按 897/100 划分训练和离线验证。检查 Panda 动作单位、终止与超时、50 步上限。使用 20 个验证回合锁定 CKPT，记录校验值。后续使用同一个冻结版本。HARDWARE.md 须已导出 VLA_GPU_UUIDS。先做不更新参数的纯采集对照。

```bash
python study.py rollout runs/rollout --mode vla --checkpoint "$CKPT" --steps 8192 --repeats 4
```

## 2. 选择训练分支

以下均为 Bash。先将 ALG 显式设为 ppo 或 sac。未设置时不执行学习。完整双基准独立运行两次本节及第 3 节。以下命令统一固定 16 环境、全局批量 64、8192 条交互、卡序 0123。三位布局分别指定仿真、推理、学习卡数。211 为双卡仿真，121 为独立双卡推理，112 为 DataParallel 双卡学习。单次运行固定角色。

```bash
case "${ALG:?明确指定本次参考负载 ppo 或 sac}" in
  ppo)
    PREFIX=ppo_
    SHORT=(--algorithm ppo --rollout-size 512 --epochs 4)
    FORMAL=("${SHORT[@]}")
    MEM=()
    python train_ppo.py runs/ppo_smoke --mode vla --checkpoint "$CKPT" --single --steps 512 --envs 16
    ;;
  sac)
    PREFIX=
    SHORT=(--algorithm sac --warmup 128)
    FORMAL=(--algorithm sac --warmup 1024)
    MEM=(--limit 16)
    python train.py runs/sac_smoke --algorithm sac --mode vla --checkpoint "$CKPT" --single --steps 512 --warmup 128 --envs 16
    ;;
  *) echo "Unknown workload" >&2; exit 2 ;;
esac
COMMON=(--mode vla --checkpoint "$CKPT" --envs 16)
python study.py io "runs/${PREFIX}diagnostic" "${COMMON[@]}" "${SHORT[@]}" --steps 512 --repeats 1 --diagnose
python build_dashboard.py runs
```

检查每个角色与物理 UUID、显存和实际渲染卡一致。核对每个短程运行 512 条经验。PPO 完成 1 轮、32 次联合优化，SAC 预热 128 后完成 96 次全局更新。拒绝 NaN。对照 FP32 和 uint8 的输入归一化、阶段耗时和传输字节。诊断额外同步，禁止用于性能排名。在新窗口单独采集获准的 profiler 轨迹，无法采集时只报告主机区间。用 TIMELINE.md 检查初始观测、reset、版本与数据交接。

## 3. 分支内的调度优化

各 study.py 命令可先加 --plan 估算运行数。先比较整批、拆组串行与拆组流水。再测三种布局与三种时序的组合。预算紧时仅执行 placement 并使用其中 121 子集回答第一问。保持硬件监控选项一致。PPO 只允许同轮内重叠，SAC 检查末行 pending=0 和训练量。正式工作量、版本语义见 POLICY.md。

```bash
python study.py closed "runs/${PREFIX}closed" "${COMMON[@]}" "${FORMAL[@]}" --steps 8192 --repeats 4
python study.py placement "runs/${PREFIX}matrix" "${COMMON[@]}" "${FORMAL[@]}" --steps 8192 --repeats 4
if [ "$ALG" = sac ]; then python profile_plan.py runs/matrix; fi
```

HARDWARE.md 第四节提供图像格式、卡序和 CPU 许可集的额外对照。PPO 使用对应 ppo_ 前缀，改用本节 FORMAL 参数，不传 --warmup、--limit。不要用回放成本模型预测同步 PPO。以下预检命令只演示一个点。对各候选登记预留阈值及复核结果。K=2 的拆组串行另加 --serial，未指定则使用流水。

```bash
python preflight.py "runs/preflight/${ALG}-211-k2-pipe" --algorithm "$ALG" --checkpoint "$CKPT" \
   --layout 211 --groups 2 --envs 16 "${MEM[@]}" --steps 2048 --reserve-mib 4096
```

匹配搜索固定 E=16、SAC 的 H=16，每个点编码为 [布局字符串,K,时序]，时序 1 表示串行，2 表示流水。公共起点为 ["211",1,1]。每支使用自己的排除清单 runs/ppo_exclude.json 或 runs/sac_exclude.json，依据 headroom.json 中的 matched_point，全部可行时写 []。每种优化器查询 4 点，所有方法共用屏蔽集合与起点。测过全部布局时不得将全表成绩提前泄漏给优化器。完整矩阵只用于事后对照。

```bash
python study.py tune "runs/${PREFIX}tune" "${COMMON[@]}" "${FORMAL[@]}" --steps 8192 \
  --grid matched --budget 4 --repeats 3 --exclude "runs/${ALG}_exclude.json"
```

## 4. 验证与报告

按 DATA_CONTRACT.md 第 5 节，在锁定调度后测试基础模型和每种方法的 actor.pt。将方法、训练种子与复用的候选路径记录在 manifest，使用 runs/test/ppo-方法-种子 或 runs/test/sac-方法-种子 等独立目录。检查每个候选都使用相同的 100 个最终测试种子与初始观测哈希。不要把训练期间的成功次数当作独立评估。给出分支内配对增益、每轮工作量、卡秒、显存余量、任务成功率及其区间。

复制 report.md 为 report-server.md，增补各负载的实测章节。保留图中计时单位与时间来源，区分同步诊断、正式计时和历史仿真。记录失败与修改。在项目根目录执行下列命令，检查 dashboard 中的分支、图表、导出清单和每一项警告。只交付获准的脱敏指标。报告和修改补丁另存。

```bash
python build_dashboard.py runs
python export_results.py --out vla-results.zip
```
