# 实验报告的复现与核验 · v4.1

## 从研究问题找到证据

| 章节 | 主要问题 | 依据 | 当前状态 |
|---|---|---|---|
| 1–2 | 同一张卡为什么会有不同用途？哪些量必须保持不变？ | report.md 图 1、表 1，POLICY.md，训练入口和学习器 | 工作量与同步规则已定义，实际环境按 manifest 复核 |
| 3 | 如何用有限次测量识别可行点？ | SEARCH.md，advanced_search.py，opt_metrics.py，optimization-queries.csv | 模型已实现，需服务器计量 |
| 4 | 更快是否也更省电？前沿覆盖了多少？ | 表 3，optimization-trials.csv，optimization-data.json 中的 queries 和 pareto | 需四卡功率和图像有效载荷 |
| 5–6 | 何时重新分配辅助卡？切换开销是否抵消收益？ | 图 5、6，ROLLING.md，rolling.py，decisions.csv，optimization-pairs.csv | 决策接入两支训练循环，需分别测试自然与扰动场景 |
| 7.1 | 旧模型中噪声怎样改变搜索效果？ | 图 7、8 和表 6，checks/virtual 下四组已归档的 search.csv 和 summary.csv | 仅为历史离散事件证据 |
| 7.2–8 | 硬件上的调度收益与任务质量如何？ | optimization-results.md、report-results.md、evaluation.csv 和两份看板 | 等待正式结果。尚无四卡性能排名 |

## 服务器实验

按 [agent.md](agent.md) 记录检查点、版本、数据校验值、测试种子和硬件限制。在新实验目录依次执行共同准备、精度与硬件检查、第一至第四层、独立评价和 TXT 导出。命令和分支选择以该文档为准，禁止同机并发测速。预算不足时记录未完成的层次。不要重复运行旧 CPU 和离散事件实验来替代缺失的四卡结果。

按 [FAST.md](FAST.md) 核对表 5 启动上界和 reuse.csv。图 6 的留出屏障以 locked.json 为准。第三层每个方法的每次查询都计入预算，统计实际用卡量时按真实启动去重。先在完整约束下计算可行集，再重新取三目标非支配集合，分母只用本次已测可行点的合并前沿。复测排除不可行和缺失记录，须同时给出两类数量。第四层每次运行整体是一条样本，16 窗不是 16 次独立重复。以同种子配对，报告各策略相对于两种固定布局的结果，单列规则与不计切换代价的消融。

## 图 7、图 8 与表 6 的历史数据

四组目录依次为 checks/virtual、其下的 random_start、noise5 和 noise10。每个目录的 search.csv 保存四类设定、四种方法与 100 个种子的选择记录。先对同一场景和方法的 gap_pct 取均值，再对四个场景的 mean_gap_pct 等权平均。最后保留两位小数。评分是 100 × (所选点真实模型耗时 / 同场景枚举最短耗时 − 1)，与吞吐提高的分母不同。

每种设定枚举 81 点，四组比较共用最初 324 个服务时间。种子为 0–99，随机初始点和扰动分别偏移 1000 与 2000。相同场景和种子共用观测误差。每次查八个不同点，按带扰动的吞吐选优，再用原始模型评分。涉及 virtual_study.py、optimize.py 和 checks/virtual，不含 v4 的硬件约束、NSGA-II 或滚动决策。早期环境为 Python 3.12、NumPy 2.2.6。若需复算旧研究，先复制历史目录，避免生成脚本覆盖归档。checks/rollout 和 checks/closed 另存早期 CPU 原型，仅用于教学。

## 收到唯一附件后

使用本包的 Python 3.10+ 标准库工具。输出目录必须为新目录。

```bash
python results_txt.py check results.txt
python results_txt.py rebuild results.txt --out recovered
```

逐项处理 warnings.json。对同一分支、同一场景的共有种子比较。以 optimization-results.md 回填第 7.3 节，联动修订摘要、图注、局限和结论。缺测写明原因。优化看板可以导出 SVG，细粒度流向图由 trace-编号下的 events.csv 和 flows.csv 重画。详见 [RESULTS.md](RESULTS.md)。

## 生成可编辑论文

report.md 是文稿源。图 1、2、5、6 分别使用 build/decision、hw、helper、shared，包内已有 TikZ、PDF 和 PNG。图 3、4 使用 examples/schedule 的 ppo_example.png 和 example.png，SVG 原件可直接放大。用 TIMELINE.md 的 CSV 接口更新。图 7 和图 8 用归档 CSV 绘制，运行 `python build/pilot_figures.py --render` 可重新排版，不重新执行搜索。图 7 读取无噪声顺序，逐次计算前缀最小耗时与枚举最优值的比值减一。图 8 按原选择的 gap_pct 不大于 5 计算命中率。修改图形时先用 XeLaTeX 编译相应 tex，再用 Ghostscript 生成同名 PNG。全文需要 XeLaTeX、ctex、Fandol、python-docx。以下命令会写同名文件，先留存上版。

```bash
python make_report.py
python build/word.py
```

PDF 用矢量图，Word 用 PNG 和原生可编辑数学对象。变更公式时同步更新 build/word.py 中的数学对象并检查两个版本。新增实测图时核对图路径、图号和分页。报告首页的姓名、学号和班级留给作者填写。

## 最终核查

| 维度 | 复核标准 |
|---|---|
| 研究贡献 | 说明同一训练负载下，作业间选点和作业内控制分别优化什么，注明相关方法出处 |
| 公平性 | 同一分支的工作量、阈值、启动条件、预算和复测种子匹配，失败计费，重用不重复计样 |
| 证据 | 区分历史模型、人工延迟、微基准估计、主机时段、整卡采样与真实任务成功率 |
| 统计 | 报告有效配对数、均值、样本标准差、负结果，单个配对不填标准差。不同搜索种子下同一复测种子不视为独立重复 |
| 可复现性 | 交叉核验 manifest、查询记录、完整窗口、评估来源、版本标识和 TXT 校验值，复查 PDF 与 Word 图表单位 |
