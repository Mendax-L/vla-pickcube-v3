# 四卡 VLA 训练调度实验室 · v4.1

研究目标是在同样的任务、学习工作量和硬件预算下，选择 GPU 分工，并判断训练途中切换辅助卡能否节省时间。先看 [十二页报告](report.pdf)、[可编辑 Word](report.docx) 和 [优化看板](optimization.html)。看板初始只展示机制，读入服务器结果后显示测量值。

| 层次 | 要回答的问题 | 入口 |
|---|---|---|
| 1 | 把一批拆成两组，再重叠仿真与推理，各需要付出多少代价？ | [时间线](TIMELINE.md) · [硬件诊断](HARDWARE.md) |
| 2 | 三种分卡与三种时序组成九个点，只测四点能否选到合适方案？ | fast_study.py static · [策略语义](POLICY.md) |
| 3 | 显存、CPU 和链路有上限时，哪个搜索器更快找到可行方案？耗时、能耗和上传量怎样权衡？ | [约束贝叶斯优化与 NSGA-II](SEARCH.md) · fast_study.py static |
| 4 | 看到瓶颈变化后，切换 GPU 2 的活动角色是否值得？ | [滚动时域调度](ROLLING.md) · fast_study.py rolling |

[从这里开始](START_HERE.md) · [服务器 Agent 手册](agent.md) · [数据与仿真](DATA_CONTRACT.md) · [单文件回传](RESULTS.md) · [复现核验](REPRODUCE.md)

任务采用 ManiSkill PickCube-v1、Panda、LeRobot SmolVLA。完整包随附原始示范，轻量包须使用同一份压缩文件。冻结基础模型，分别支持残差 PPO 和 SAC。按实际样本复用规则选择负载，两个分支独立统计。服务器训练结束后，只回传 **results.txt**。读取旧版 TXT 和复用已有实验的边界见 RESULTS.md。

[硬件看板](hardware.html) 由 `python build_dashboard.py runs` 填入诊断与前两层数据。[优化看板](optimization.html) 由 `python fast_study.py view` 填入后两层数据。两份结果都在 runs 下，均可离线打开。回传后也能按 TXT 重建。当前报告只有历史虚拟实验的定量结果，新增四卡比较待服务器完成。

## 节省机时和查看时间线

新批次按 [FAST.md](FAST.md) 合并第一至第三层相同配置的实际启动，原有训练工作量、查询预算、场景与种子数不变。所有训练计时结束后，可用 fast_study.py evaluate --workers 4 并行评估独立策略。已有 v4 数据不要重跑。接收端从 results.txt 中恢复 reuse.csv，沿物理来源追溯共享记录。

[报告第 4 页](report.pdf#page=4) 的图 3、图 4 可放大查看原始 [PPO 时间线](examples/schedule/ppo_example.svg) 和 [SAC 时间线](examples/schedule/example.svg)。两张是同一绘图工具生成的示例。图 7、图 8 来自已归档的虚拟实验。

## 辅助教学材料

teaching.html、guide.pdf 和 index.html 沿用早期的回放模型与假设数值。它们用于理解依赖和容量上界。下面的旧 CPU 演示按需阅读，服务器无须重跑。

## 早期 CPU 演示的复现

使用 Python 3.10+、PyTorch 2.x、NumPy。运行目录为 vla-rl。每次命令使用新输出目录。

```bash
python -m unittest test test_rl test_pipeline test_study
python study.py rollout runs/intro
python study.py closed runs/learn
python profile_plan.py runs/learn
python study.py tune runs/short --steps 512 --warmup 128 --repeats 2 --budget 4 --max-groups 4
python study.py placement runs/preview --mode vla --algorithm sac --plan
```

前三种 study.py 阶段固定环境总数。整批串行标为 whole，拆成两组串行为 split，同样两组流水为 pipe。rollout 只跑基础策略，closed 加入更新，placement 比较三种四卡布局。最后 tune 在不同分卡、分组、环境数和欠额阈值下等预算搜索。CPU 环境仅使用逻辑布局 111。服务器始终显式传 --mode vla --checkpoint 路径。默认 toy 既不加载模型也不使用 GPU。

## 关键文件

| 文件 | 阅读重点 |
| --- | --- |
| backend.py | Groups.advance 中的任务依赖。Mani 通过进程和 CPU 传输观测，Frozen 每步取第一个动作。 |
| train_ppo.py、ppo.py | 同步采样、分环境 GAE、本轮数据打乱、更新和发布屏障。 |
| schedule_plot.py、trace_adapter.py | 统一事件格式、箭头关系与固定 SVG 图。 |
| train.py | 采集线程、容量 2 的交付队列、更新节奏、权重发布、计时。--groups 2 默认串行，另加 --pipeline 即可流水。 |
| sac.py、scheduler.py | 环形回放、双 Q、固定温度 SAC、更新欠额。scheduler.py 的 example.csv 模式仅作说明。 |
| study.py、profile_plan.py | 配对实验、串行测量驱动的流水预测、独立检验。 |
| advanced_search.py、opt_metrics.py | 约束搜索、非支配排序、功率积分和硬件约束。 |
| rolling.py、opt_study.py | 边界决策与活动角色切换、服务器试验、续跑和评价。 |
| opt_contract.py、results_txt.py | 重新核对决策和复测映射，往返单文件，导出配对、曲线、图和附录。 |
| optimize.py | 等预算随机、邻域贪心、模拟退火和离散 GP-UCB。旧版 search.py 只作历史对照。 |
| convert.py | 重放后的 Panda PickCube 示范转为 LeRobot 数据。不能直接生成基础权重。 |
| checks/rollout、checks/closed、checks/tune | 本机 CPU 实际采集日志。模型权重未打包。 |

## 读懂输出

- measurements.csv 每次独立运行一行。rate 是总经验数除以应用内墙钟时间，含预热、首次推理和清空欠额，不含进程启动、环境创建、模型装载与保存。process_s 记录整个子进程时间。单次 summary.json 的 transitions_s 排除了预热，口径不同。
- timeline.csv 可按 cycle、group、stage 画甘特图，单位秒。init 只含初始编码。act 是残差动作，step 含 IPC 和部分重置，infer 与 reset_infer 分别是常规和重置补算，sample 与 learn 是抽样与更新。汇报重叠须注明是主机事件。
- trace.csv 每批记录累计计时与更新数。wait_s 是消费者等交付队列，sample_s 含抽样及版本统计，train_s 含数据搬运，三者不能与并发的采集线程直接相加。high_trigger 表示接收批次后欠额达到阈值。mean_sample_version_age 是最近一次抽样的版本差。p95_version_gap 是每批处理完时已发布版本与该批行为版本的差，和抽中样本年龄不同。
- comparison.json 记录配对增益。profile_plan.json 给出预测、验证集表现和相对实测最佳的时间损失。selected.json 记录布局、分组、环境数、阈值和是否流水。tune 复用相同配置、种子的结果，每种方法仍按一次查询计费。actor.pt 仅供残差策略评估，不能恢复整个训练。
