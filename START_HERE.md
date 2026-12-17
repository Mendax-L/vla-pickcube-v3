# 四卡 VLA 训练调度 · v3

- **只需要画图**　打开 [时间线手册](TIMELINE.md)。将 events.csv 和可选的 flows.csv 交给 schedule_plot.py。可直接查看 [同步 PPO 示意图](examples/schedule/ppo_example.svg) 和 [异步 SAC 示意图](examples/schedule/example.svg)。
- **先学调度**　打开 [离线看板](hardware.html)，从策略版本和数据生命周期理解两类训练的并行边界。学习算法未预选。读 [实验设计](POLICY.md) 区分调度效果与算法效果。
- **上服务器**　完整包含 PickCube-v1.zip，轻量包可沿用同一原始文件。仍需 SmolVLM2-500M-Video-Instruct 模型缓存或访问权限和兼容的 GPU 环境。将项目解压至新目录，交给服务器 Agent 读取 [agent.md](agent.md)。不要用旧版指令覆盖新协议。
- **看结果**　服务器生成 runs/dashboard.html 和 vla-results.zip，诊断记录附带 CSV 与 SVG。报告现有数值仅为已有虚拟实验与 CPU 数据。硬件与 PPO 的实测章节待服务器结果补充。

可以发给服务器 Agent 的指令如下。

> 按 agent.md 和 POLICY.md 先核对实际更新对象、行为策略版本和历史样本复用规则。按已指定的训练负载执行，未指定时先完成共同准备和采集基线，不替我选主算法。按 DATA_CONTRACT.md、HARDWARE.md 和 TIMELINE.md 记录数据、图表、失败及版本修改。正式计时禁用诊断同步，分支独立报告。核对导出包，不上传外部服务。
