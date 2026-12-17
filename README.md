# 四卡训练调度实验室

**v3 的两个入口**　[从 CSV 画设备与数据流时间线](TIMELINE.md) · [确认策略语义和研究分支](POLICY.md)。SAC 和同步 PPO 都是可选残差负载。下方教学复现与原回放模型只适用于 SAC。

[先读服务器交接](START_HERE.md) · [打开硬件看板](hardware.html) · [查看硬件对照实验](HARDWARE.md)

看板按数据形状计算主机与 GPU 之间的有效载荷。正式实验采集拓扑、整卡显存和利用率、进程显存、CPU 线程、回放与学习时间。按 `python build_dashboard.py runs` 生成可离线打开的 `runs/dashboard.html`，对照分析按种子配对。仅使用 Python 标准库生成页面，浏览器无需联网。

**服务器执行版 v3.0**　从 [DATA_CONTRACT.md](DATA_CONTRACT.md) 和 [agent.md](agent.md) 开始。正式数据为随包的 PickCube-v1 PPO 关节增量轨迹。下面的本地教学流程为可选阅读，服务器不需要重跑旧 CPU 实验。

课程报告见 [PDF](report.pdf) 和 [可编辑 Word](report.docx)。复现实验数据请阅读 [REPRODUCE.md](REPRODUCE.md)。下文的交互演示和 CPU 流程是辅助材料，服务器配置另见 agent.md。

建议按以下顺序学习。

1. 打开 **teaching.html**。时间游标放在 12 ms，找出 A 和 B 各自在做什么，再点击“回放变慢”。数字是可调假设。
2. 读 **guide.pdf** 和 **report.md**，了解依赖、批量效率、回放和训练的关系。旧 index.html 仅用于解释稳态容量上界。
3. 先在 CPU 验证顺序和更新数，再把本目录交给服务器 Agent，按 **agent.md** 操作。请勿将 CPU 结果作为 GPU 结果。此项目不操作真实机器人。

## 本地复现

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
| optimize.py | 等预算随机、邻域贪心、模拟退火和离散 GP-UCB。旧版 search.py 只作历史对照。 |
| convert.py | 重放后的 Panda PickCube 示范转为 LeRobot 数据。不能直接生成基础权重。 |
| checks/rollout、checks/closed、checks/tune | 本机 CPU 实际采集日志。模型权重未打包。 |

## 读懂输出

- measurements.csv 每次独立运行一行。rate 是总经验数除以应用内墙钟时间，含预热、首次推理和清空欠额，不含进程启动、环境创建、模型装载与保存。process_s 记录整个子进程时间。单次 summary.json 的 transitions_s 排除了预热，口径不同。
- timeline.csv 可按 cycle、group、stage 画甘特图，单位秒。init 只含初始编码。act 是残差动作，step 含 IPC 和部分重置，infer 与 reset_infer 分别是常规和重置补算，sample 与 learn 是抽样与更新。汇报重叠须注明是主机事件。
- trace.csv 每批记录累计计时与更新数。wait_s 是消费者等交付队列，sample_s 含抽样及版本统计，train_s 含数据搬运，三者不能与并发的采集线程直接相加。high_trigger 表示接收批次后欠额达到阈值。mean_sample_version_age 是最近一次抽样的版本差。p95_version_gap 是每批处理完时已发布版本与该批行为版本的差，和抽中样本年龄不同。
- comparison.json 记录配对增益。profile_plan.json 给出预测、验证集表现和相对实测最佳的时间损失。selected.json 记录布局、分组、环境数、阈值和是否流水。tune 复用相同配置、种子的结果，每种方法仍按一次查询计费。actor.pt 仅供残差策略评估，不能恢复整个训练。
