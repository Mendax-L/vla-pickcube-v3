# 实验报告的复现与核验

## 报告结构

- 引言从 AI 基础设施的资源分配问题引出机器人闭环训练的依赖，相关工作交代既有方法的适用范围。
- 系统模型区分交付队列与回放池，固定更新量，确定作业结束条件。
- 研究方法把仿真与推理分组、采样和更新写在同一事件时间轴上。
- 结果部分用固定单卡学习耗时的配对负载分离回放占比的影响，用相同查询预算检验搜索方法，再以 CPU 短测检查阶段时间不变的假设。
- 结论区分模型内的调度规律、原型计时和真实四卡验证。

## 复现步骤

在本目录使用 Python 3.12 和 NumPy 2.2.6。前四步无需 GPU、模型或 PyTorch。生成脚本会重写同名统计文件。

```bash
python virtual_study.py
python sensitivity.py
python analyze_report.py
python -m unittest test_virtual
```

表 1 由 virtual_study.py 的 SCENARIOS 给定。每类负载计算 81 个配置，时间单位是无量纲设定，未拟合任何 RTX 设备。全局训练批量为 64，学习端执行 1792 次更新。初始环境和动作视为已就绪，仿真内不计策略副本更新与进程启动开销。模型中的阈值和队列行为与 train.py 一致。两张卡的吞吐倍率是仿真假设，不能与实测数据混合。

表 2 使用 checks/virtual/oracle.csv 的 best_211、best_121、best_112。文中对比的是相同 K、E、H 的后两列，而该文件中 saving_pct 使用不同的固定起点，不能替代正文百分比。图 5 使用 sensitivity.csv 的 saving_pct，按 100 × (1 − T112/T121) 计算。交点由二分法求得。

表 3 分别读取 checks/virtual、random_start、noise5、noise10 下的 search.csv。每种情况包含四种模拟负载 × 四种算法 × 100 个搜索种子。不同情况重用同一组 324 个确定性服务时间，不能把这些虚拟查询称为新增硬件试验。查询种子为 0 至 99，随机起点种子加 1000，误差种子加 2000。同一场景下所有算法共享相同的观测噪声向量。各算法均保留观测吞吐最好的已查配置，事后用无噪声表评价。GP-UCB 固定核和噪声正则由 optimize.py 给出。精确重现时使用相同 Python、数值环境和候选顺序，接近并列时浮点误差可能改变选择。

正文第 4.3 和第 5 节仅使用 checks/rollout 与 checks/closed 下的 18 份本地 CPU 日志，统计量见 checks/report_stats.json。复算脚本对时间区间求并集，保证不会把重叠部分重复相加。完整 CPU 原型采用 PyTorch 2.15.0、单线程张量运算、macOS arm64、Python 3.12.16。重新跑原型的实时时长受系统负载影响，具体命令见 README.md。

## 排版

报告文件为 report.md、report.docx、report.tex、report.pdf。图 1 和图 5 分别由 figures.py 生成的 fig1 和 fig2 渲染，图 2 的独立源文件为 build/hw.tex。图 3 和图 4 为 TIMELINE.md 对应的示意图，附 PNG 用于排版，SVG 用于重画，报告编译使用 XeLaTeX、ctex、Fandol、TikZ、Ghostscript。可编辑 Word 生成器另需 python-docx。正文中三条公式与 Word 的数学对象对应，修改公式后需同步检查 Word 生成器。

```bash
python figures.py
xelatex -halt-on-error -interaction=nonstopmode -output-directory=build build/hw.tex
gs -q -dBATCH -dNOPAUSE -sDEVICE=png16m -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -r224 -o build/hw.png build/hw.pdf
python make_report.py
python build/word.py
```

## 证据核对记录

| 维度与问题 | 核对结果 | 依据与限制 |
|---|---|---|
| 研究贡献是否独立？ | 有独立配对实验 | 在保持单卡学习耗时不变时改变回放占比。既有分组思想在引言引文 [3] 中归属原研究。 |
| 表述和术语是否一致？ | 已核对 | 卡数为固定总量，时间缩短率、吞吐增益和超额时间使用不同分母。图 5 转移一张卡，未增购设备。 |
| 搜索是否公平？ | 模型内可核验 | 每个方法查询八个不同点；有随机起点与两组观测误差对照。最优点集中在搜索边界，不能外推任意负载。 |
| 性能是否有所验证？ | 仿真与 CPU 支持；四卡待验证 | 表 2、图 2 仅支持模型内的 15.91%、0.98% 与交点。CPU 测量只支持主机事件重叠及吞吐变化。 |
| 设计是否覆盖学习质量？ | 尚缺硬件和策略实验 | 未测真实设备与任务成功率。真实服务器验证按 agent.md 执行，不能把时间缩短表述为策略收敛加快。 |
