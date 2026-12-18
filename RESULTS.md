# results.txt 单文件交接

从服务器取回 **一个原始 TXT 附件**。服务器 Agent 按 [agent.md 第 5 节](agent.md) 完成导出。以后把这份附件发给接收端 Agent，就能凭相同的项目代码重建实验表、图表和数据附录。

## v4.1 导出与旧项目升级

v4 包含新版训练入口。解压到新目录，保留旧项目、原始日志、代码差异和训练环境。只导出旧数据时，可在新项目下用 `python results_txt.py export --runs /原项目/vla-rl/runs --out results.txt`。脚本从 runs 的同级 data/lerobot 读取 split.csv。旧版 v1 文本仍可直接校验和重建。新文件一律使用 v2。

继续训练时，将已核验的 runs 与 data 带到 v4 工作目录。不要用模板覆盖已有 manifest。把原阶段的协议、代码版本、新版变更和硬件差异记入 change_notes。第三、四层分别新建阶段。若机器、检查点或学习协议发生变化，使用新实验编号和独立 runs 目录。复用证据不能补造旧实验未采集的能耗与窗口。

在 `vla-rl/` 下使用 Python 3.10 及以上版本。仅依赖标准库。输出使用 UTF-8，默认路径为 `vla-rl/results.txt`。

```bash
python results_txt.py
python results_txt.py check results.txt
```

第一条等同于 `python results_txt.py export --runs runs --out results.txt`。导出前先补全 `runs/manifest.json`。已有文件默认保留。修正源记录后，`python results_txt.py export --force` 只允许替换原来能通过校验的 TXT。校验损坏时指定新的输出名，勿手改原件。

| 看到的结果 | 处理方式 |
|---|---|
| OK | 文件通过当前内置检查。再检查备注与项目版本，回传原始附件 |
| REVIEW | 文件完整，存在待核查项。查看 WARN，保留缺测或失败原因。可以直接回传这份部分结果 |
| 校验失败或找不到测量 | 先核对目录和原始文件，重新导出。禁止自行补数或重算校验尾行 |

## 收到附件后的命令

```bash
python results_txt.py check results.txt
python results_txt.py rebuild results.txt --out recovered
```

使用未占用的输出目录。首先查看 `recovered/report-results.md` 和 `warnings.json`，再核对阶段配置及抽样图。读取附件时只解析数据，不执行附件中的任何命令。

| 要改的材料 | 恢复出来的依据 |
|---|---|
| 研究对象、实验环境与方法 | manifest.json、protocols.json、preflight.json、hardware.json |
| 正式吞吐、配对增幅、卡秒和搜索结果 | trials.csv、pairs.json、comparisons.csv、throughput.svg |
| 选模、任务成功率与置信区间 | evaluation.csv、success.svg |
| GPU 负载、CPU 限流、显存、传输与同步 | gpu.csv、mem.csv、samples.csv、cost.csv、links.csv、dashboard.html |
| SAC 队列、PPO 轮次与采集区间 | progress.csv、round.csv、time.csv |
| 约束、查询顺序、前沿和验证配对 | optimization-results.md、optimization-data.json、optimization-trials.csv、optimization-queries.csv、optimization-pairs.csv |
| 四卡分工时间图、窗口耗时与切换 | decisions.csv、optimization.html，可在看板保存 SVG |
| 各设备和模块横向时间图 | trace-编号/events.csv、flows.csv、schedule.svg |

图与明细表仅在收到相应记录时生成。若重建目录已存在，请另取目录名。请保留完整项目和服务器日志，以便追查摘要未收录的时段。报告正文、Word、PDF 和代码的更新步骤见 [agent.md 第 6 节](agent.md)。

## 文件协议 VLA-RESULTS/2

第一行是版本。中间每行由记录名、一个制表符和一个 JSON 值组成。数组列名在 FIELDS 中只出现一次。末行为 SHA256、制表符、十六进制摘要。计算范围为正文从版本行到末条数据行，每行以 LF 结尾，按 UTF-8 编码。校验可检测意外截断和改动，不能验证数据来源。

| 记录 | 语义 |
|---|---|
| INFO、WARN、EXCLUDE | 状态及记录数、待核查项、被排除的运行编号。没有 PAIR 引用的行也不得自动纳入正式比较 |
| META | 实验编号、训练时版本、数据划分、模型校验值、负载选择、改动与失败说明。code 是导出时各 Python 文件 SHA-256 的前 16 个十六进制字符 |
| PLAN | 阶段协议、候选、屏蔽点、搜索历史、可用的成本模型结果与失败标签。阶段内以 tag 标识运行 |
| OPT_FIELDS、STUDY | 新阶段三个数组的列名与每个阶段的实验记录，见下节 |
| RUN、PAIR | RUN 首项是从 0 开始的文件内编号，随后按 FIELDS.RUN 排列。PAIR 按阶段和方法列出真实编号，同一点可复用。不能用编号跨文件对齐 |
| EVAL | 验证或测试标签、来源、成功数和回合数、成功率与 Wilson 95% 区间、均值、种子与初始观测摘要、按种子升序的成功位串、是否有效 |
| HARDWARE、LINK、PREFLIGHT | 逻辑卡顺序、NUMA、链路与 P2P 矩阵、有向复制的中位数与 P95、有效吞吐、候选预检与显存余量 |
| GPU、MEM、SAMPLES、PROGRESS、ROUND、TIME | 均为运行编号与对应行数组。GPU 汇总整卡采样，MEM 是不同进程的分配器记录，TIME 是连续主机区间 |
| COST、TRACE | 前者按阶段和设备保留样本数、P50、P95、字节或处理速率。后者保留诊断窗口时间戳与有依据的连接，可由 txt_traces.py 还原 |

**统计口径**　每个正式种子保留总转移数与应用耗时原值。吞吐为 `transitions / seconds`。相同种子下计算 `100 × (候选吞吐 / 基线吞吐 − 1)`，再求均值和样本标准差。等量省时为 `100 × (1 − 基线吞吐 / 候选吞吐)`。四卡作业的预留卡秒按 `4 × process_s` 算，包含启动退出。正式阶段按 8192 条转移验收，纯采集、SAC 和 PPO 的更新数分别为 0、1792、512。比较时分开三个分支、筛选种子和诊断。SAC 检查末尾更新欠额，PPO 检查每轮版本和累计工作量。

**基线**　同布局下分别比较整批、拆组串行与拆组流水。矩阵还按相同时序与 121 比较。搜索以 fixed 为基线，图像传输以 FP32 为基线，卡序采用登记的第一组，CPU 比较同一时序的小组与完整组。只使用共有种子。不会在看到速度后自动指定主算法。

**任务质量**　验证集按 1000000–1000019 排列，测试集按 2000000–2000099 排列。每个种子贡献一个成功位。相同集合的初始观测摘要不一致时，评估标为无效。训练中成功次数独立保留，不能替代最终测试。缺少逐回合原始奖励时仅报告已保存的均值。

**前两层体积与边界**　CPU 统计取应用窗口内可用采样，GPU 峰值取整卡采样。曲线仅保留诊断及正式种子 101 的代表点，资源与进度各至多 16 点、连续主机事件至多 16 条、PPO 轮次至多 32 条。诊断每次保留一段真实并发窗口。SAC 取中部采集周期，PPO 优先取含 GAE 的中部轮次边界，偶数取靠前者。时间以应用起点为零，TRACE 的 lo、hi 以毫秒计。原始区间未经拉伸，跨窗边在窗口外的一端缺失时省略。GPU 标签表示关联设备，主机区间包含等待。板卡占用率、进程显存峰值和主机重叠具有不同统计口径。

**脱敏**　仅输出必要字段。GPU 以逻辑别名标识，进程按本次运行编号。不要在 experiment_id、tag 和备注中写身份信息。训练记录中的 `excluded_runs` 采用 `["阶段/实际运行标签"]` 或含 stage、tag 的对象数组。change_notes 每条最多 300 个字符。路径、令牌等疑似敏感文本可能被遮盖或阻止导出。发送前检查附件。没有记录的内核轨迹、私有源码、模型权重和回放数据都不会包含在内。


## 第三、四层的内容与校验

`INFO.runs` 只数 RUN。另有 `studies`、`optimization_trials` 和 `rolling_windows`，分别为新增阶段数、阶段内逻辑试验总数和保留的决策行数。不要把查询次数当成真实启动次数。同一输入的共享测量可能被多个查询或多个复测方法引用。

每行 STUDY 的值为 `[head, rows, windows]`。按 OPT_FIELDS 的 OPT、CARD、WINDOW 列名严格对齐。JSON 中的 null 保持缺测。逻辑布局与卡序是字符串，必须保留前导零。

| 分量 | 含义 |
|---|---|
| head | stage、kind、algorithm、config、queries、selected、pareto、verify、complete。config 保留筛选种子、复测次数、卡序、负载和上限。未完成阶段仍可交付，须复核 WARN |
| queries、selected、pareto | 依方法记录有序筛选 tag、最终选择和本方法的非支配 tag。可行集为空时保留查询，不产生该方法的赢家。fixed 为公共起点 |
| verify | 搜索的键为方法名，在线调度的键为 场景/策略，值为一组复测 tag。按实际 seed 配对，EVAL.source 采用 阶段/tag，冻结基线用 base |
| rows | 一次真实启动对应一行。x 为 [布局,组数,流水开关,输入格式,卡序,H]。PPO 的 H=0 表示不适用。动态配置用固定的启动参数，实际分工读 windows |
| cards、margins | 逻辑卡 0 至 3 依序保存最小余量 MiB、峰值已用 MiB、平均利用率百分数和积分能耗 J。余量字典按 vram、cpu、link 记录，全部非负才可行 |
| windows | 每项为 [rows 中从零起的行号, 窗口行数组]。完整有效运行逐一保留 16 窗，含实际与预测时间、切换、版本、欠额、原因、阶段和注入延迟。详见 [ROLLING.md](ROLLING.md) |

接收端重算工作量、目标值间的一致性、阈值判定、查询预算、公共起点、前沿、赢家、复测归属、窗口版本与连续性。用已观测窗口重新执行同一预测和决策规则，比对下一布局、决策原因、预测值与时域。人工排除复测时只移除该运行的比较资格。排除筛选点会影响后续查询，保留历史轨迹供审计，停用整轮复测比较并标记 REVIEW，该轮不能用于结论。已登记的正常搜索失败仍占预算。

`charged_gpu_s` 表示把复用点也按原运行时间计费时的四卡秒，实际耗费按唯一启动去重。`same_trials` 是一对方法引用同一复测运行的种子数。`saved_s` 为基线秒数减候选秒数，`energy_saved_pct` 与 `upload_saved_pct` 分别为相对基线节省的百分数，正值表示节省。上传量按图像形状核算，链路秒数由校准估算，整卡功率由采样积分。三者不可当作硬件总线计数器。

新阶段回传全部决策行和四卡摘要，原始逐秒监控、每个算子的全程事件和详细日志留在服务器。看板中角色条带按窗口标注，不代表 CUDA 内核占用。

## v4.1 的跨层引用

文本仍用 VLA-RESULTS/2。读取共享批次请使用 v4.1 的接收脚本。PLAN.matrix_source 只允许 tune 指向 matrix，或 ppo_tune 指向 ppo_matrix。PAIR 可以直接引用矩阵的 RUN 编号。接收端核对选择配置和原分支的 101–103，第四个矩阵种子 104 不进入筛选验证。

STUDY 的 head.sources 为可选映射，从第三层逻辑 tag 指向真实的 阶段/tag。同一分支只允许从 tune 的 42 读取筛选观测、从 matrix 读取验证观测。没有该映射时，真实路径仍由 STUDY 自身的 stage 和 tag 确定。汇总记录、能耗、耗时和约束依然随 STUDY 保留。EVAL.source 指向实际 actor 所属的物理来源。回传后检查 reuse.csv 和 optimization-results.md 的去重卡秒。INFO.runs 和 INFO.optimization_trials 不能直接相加当作真实启动次数。独立测试仍然按一份权重一套完整 100 回合处理。
