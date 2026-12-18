# 用事件表生成设备时间线

只需要 Python 3.10+ 标准库。固定色板、设备顺序、图例和坐标规则。同一份输入和相同参数会产生相同的 SVG 文件，文件中不写入生成日期、随机数或本机路径。浏览器打开后可悬停在色块上查看精确时间、组别、策略版本和记录字节数。不同机器的字体可能略有差异，最终排版建议统一安装 Noto Sans CJK SC。

## 直接看图

报告第 4 页图 3 和图 4 使用以下两张时间线。SVG 可放大查看箭头和毫秒刻度。服务器回传后按实际分支、窗口、布局和种子更新图注与正文，原始示意图保留在 examples 目录。

- [异步 SAC 示例](examples/schedule/example.svg) 在本次采集过程中，双卡学习器仍能使用之前采到的经验。
- [同步 PPO 示例](examples/schedule/ppo_example.svg) 按版本观察本轮最后一组仿真、GAE、更新、权重传输和下一轮的起点。

两个 CSV 示例为手工构造的局部时间窗，省略一些细节，展示画图接口。禁止把示意用时、设备占用或空白当作机器测量。PPO 图只标出首个小批次上传，将后续工作合并在本轮更新中。

## 服务器产物

在 vla-rl 下运行。RUN 指向一次 trial，目录内有 config.json、summary.json、timeline.csv。选择带同步诊断的记录时还应有 costs.csv。以默认 16 个环境为例，PPO 第 31 个零基周期结束第一轮。短程单轮诊断只到周期 31，可选 30 到 31。要看发布后开始采集的时刻，请用至少两轮的记录。

```bash
RUN=runs/ppo_diagnostic/121-fp32-0123-101
python trace_adapter.py "$RUN" charts/ppo
python schedule_plot.py --run "$RUN" --cycles 30 31 --compact --out charts/ppo/boundary.svg
python schedule_plot.py --events charts/ppo/events.csv --flows charts/ppo/flows.csv \
  --cycles 12 13 --flow-mode data --out charts/ppo/collection.svg
```

使用 SAC 时，示例运行目录为 runs/diagnostic/121-fp32-0123-101。默认采集 512 条，预热 128 条，可以查看第 12 至 13 个向量周期。

```bash
RUN=runs/diagnostic/121-fp32-0123-101
python schedule_plot.py --run "$RUN" --cycles 12 13 --compact --out charts/sac.svg
python build_dashboard.py runs
python results_txt.py
python results_txt.py check results.txt
```

服务器看板默认预览中间两个采集周期。回传的 [results.txt](RESULTS.md) 为每次诊断保留一个窗口。PPO 优先保留有 GAE、更新和策略发布的轮次边界，SAC 保留中部采集周期及同窗事件。接收端执行 `python results_txt.py rebuild results.txt --out recovered` 可生成 trace-编号/events.csv、flows.csv 与 schedule.svg。图中默认仅显示数据交接箭头，表中另含有证据的执行依赖。普通计时只提供主机阶段，用 --run 可以单独重画。训练脚本不在正式时间窗口内绘图。

## 接入其他训练框架

例如已有 LeRobot 日志或 profiler 导出的 CSV，可以直接整理为两张 UTF-8 表，省去适配器。最少只需要事件表的五个必填字段。所有时间戳用同一个原点和同一时钟，单位毫秒。仅有总时长、平均耗时或各卡利用率无法还原并行关系。若原表记录开始时刻和持续时间，结束时刻等于二者之和。

```csv
id,device,module,start_ms,end_ms,label,cycle,group,version,bytes,kind
a,GPU 0,仿真,0,4,物理与渲染,0,0,0,0,sim
b,GPU 0,观测回传,4,5,D2H,0,0,0,393216,transfer
c,CPU,图像预处理,5,7,池化,0,0,0,0,cpu
```

| events.csv 列 | 意义 |
|---|---|
| id | 必填。一次事件的唯一标识，跨进程也不能重复 |
| device、module | 必填。构成泳道键。可使用 CPU、GPU 0、GPU 1、GPU 2+3、Host 或其他资源名 |
| start_ms、end_ms | 必填。有限数值，结束严格晚于开始。允许初始化的负时间 |
| label | 色块文字，缺省为模块名 |
| cycle、group、version | 向量仿真周期、组号和行为或发布版本。未知留空，跨组为 -1 |
| bytes | 该事件显式处理的有效载荷字节数，0 为无记录或空载荷 |
| kind | sim 仿真、infer 推理、transfer 搬运、cpu 主机计算、replay 经验处理、learn 更新、sync 发布、wait 等待。缺省为 cpu |

```csv
source,target,label,bytes,kind
a,b,渲染完成,0,dependency
b,c,RGB 回传,393216,data
```

flows.csv 的 source、target 必填，必须是已有事件 ID。实线 data 表示数据交接，虚线 dependency 表示执行依赖。label、bytes 可省略。箭头从源事件结束指向目标事件开始。源尚未结束时，不能把两个重叠区间强行相连。流式处理应记录分块完成与分块消费，或不画该边。对真实拷贝要单独记录有时间宽度的 transfer 事件。同一张量可能同时标在事件和边上，不能累加为实际总线字节数。

## 重画与比较

```bash
python schedule_plot.py --events examples/schedule/events.csv --flows examples/schedule/flows.csv \
  --start-ms 0 --end-ms 45 --title "四卡设备时间线  /  仿真、推理与学习" \
  --note "示意数据，非服务器实测    ·    异步残差 SAC    ·    112 布局    ·    两个环境组    ·    每组 8 个环境" \
  --out charts/sac-example.svg
python schedule_plot.py --events examples/schedule/ppo_events.csv --flows examples/schedule/ppo_flows.csv \
  --start-ms 0 --end-ms 48 --title "四卡设备时间线  /  PPO 轮次边界" \
  --note "示意数据，非服务器实测    ·    同步残差 PPO    ·    112 布局    ·    更新区间合并显示，仅标第一批上传" \
  --out charts/ppo-example.svg
```

- --cycles A B 接受含首尾的整数周期范围，先确定窗口，再画该时段内全部并发工作。若要横向比较两次运行的绝对速度，统一 --start-ms、--end-ms 和 --width，默认宽度 1640 像素。两种时间选择不能混用。
- --flow-mode 可选 all、data、none。边太多时缩小窗口，超过 60 条边省略编号气泡，事件超过 1800 个要求缩窗。--compact 隐藏没有活动的行。默认保留输入中出现的全部泳道。
- 同设备同模块发生重叠时自动分行，右列以当前时间窗内区间并集为准。不同模块的行不能直接相加。极短区间只画细线，真实持续时间保留在悬浮提示里。
- costs.csv 使用同步诊断墙钟时长，含等待。普通 timeline.csv 只标 Host。设备标签指调用所关联的设备，联合区间保留为 GPU 2+3。GPU 真实内核、真实 DMA 和 CUDA 上下文切换需 profiler 的带时间戳轨迹。适配器不会依据卡位或事件相邻关系猜测 P2P 传输。

## 在线调度的两种时间尺度

`python fast_study.py view` 从各阶段 study.json 生成 runs/optimization.html 和合并 decisions.csv。选择第四层、场景、策略与种子，横轴为应用起点后的秒数，四条设备轨道按每窗的实际角色着色。查看辅助卡变化、决策与切换标记、预测和实测时间，再保存 SVG。收到 results.txt 后可在 recovered/optimization.html 重画相同窗口。

细看单次运行时，仍可用本手册的 trace_adapter.py 读取 runs/dyn_ppo/标签 或 runs/dyn_sac/标签。timeline.csv 中 schedule_decision 是边界的决策与显存检查，role_switch 是发生切换时的主机同步区间。它们用同一时间原点。设备分工不能推导出内核的起止或真实 PCIe 字节数。逐模块流转优先看单独采集的诊断轨迹，第四层正式运行不启用同步诊断。
