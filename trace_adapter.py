"""Convert one SAC/PPO training run to wall-clock events and proven dependencies.

Usage: python trace_adapter.py RUN OUT_DIR

Device names on diagnostic intervals identify the devices synchronized by Costs.
These are host spans, never kernel occupancy. With timeline.csv alone all spans
stay on Host. Empty version means unknown. Zero bytes means no amount recorded
or an empty payload. Edge bytes annotate known tensors, not additive bus traffic.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


EVENT_FIELDS = tuple("id device module start_ms end_ms label cycle group version bytes kind".split())
FLOW_FIELDS = tuple("source target label bytes kind".split())

# kind, module, short label. Avoid recreating transfers from placement alone.
_PHASES = {
    "sim_startup": ("sim", "仿真", "环境初始化"),
    "sim_step_input_h2d": ("transfer", "仿真", "动作上传"),
    "sim_reset_input_h2d": ("transfer", "仿真", "重置掩码上传"),
    "sim_physics_render": ("sim", "仿真", "物理与渲染"),
    "sim_reset": ("sim", "仿真", "部分重置"),
    "sim_observation_d2h": ("transfer", "仿真", "观测回传"),
    "ipc_pickle_send": ("cpu", "进程通信", "指令发送"),
    "ipc_observation_send": ("cpu", "进程通信", "观测发送"),
    "ipc_wait": ("wait", "进程通信", "等仿真进程"),
    "ipc_recv_unpickle": ("cpu", "进程通信", "接收与解包"),
    "ipc_cpu_concat": ("cpu", "进程通信", "合并观测"),
    "cpu_image_features": ("cpu", "视觉预处理", "图像转换与池化"),
    "vla_startup": ("infer", "基础策略", "模型初始化"),
    "vla_rgb_h2d": ("transfer", "基础策略", "图像上传"),
    "vla_resize_normalize": ("infer", "基础策略", "缩放与归一化"),
    "vla_qpos_h2d": ("transfer", "基础策略", "关节上传"),
    "vla_processor_reset": ("infer", "基础策略", "输入处理与重置"),
    "vla_forward": ("infer", "基础策略", "动作块预测"),
    "vla_postprocess_d2h": ("transfer", "基础策略", "后处理与动作回传"),
    "cpu_residual": ("cpu", "采集", "残差与动作合成"),
    "queue_put": ("wait", "交付队列", "入队含等待"),
    "queue_get": ("wait", "交付队列", "出队含等待"),
    "replay_insert": ("replay", "回放池", "写入经验"),
    "replay_sample": ("replay", "回放池", "随机抽批"),
    "sac_startup": ("learn", "SAC 训练", "学习器初始化"),
    "sac_batch_h2d": ("transfer", "SAC 训练", "样本上传"),
    "sac_batch_cpu": ("cpu", "SAC 训练", "批次准备"),
    "sac_critic": ("learn", "SAC 训练", "双 Q 更新"),
    "sac_actor": ("learn", "SAC 训练", "策略更新"),
    "sac_target_and_loss_readback": ("learn", "SAC 训练", "目标网络与损失回读"),
    "policy_snapshot": ("sync", "策略发布", "策略快照"),
    "policy_install_cpu": ("sync", "策略发布", "加载策略"),
    "ppo_gae": ("cpu", "PPO 轨迹", "优势与回报"),
    "ppo_minibatch_cpu": ("cpu", "PPO 轨迹", "抽取小批次"),
    "ppo_batch_cpu": ("cpu", "PPO 训练", "批次准备"),
    "ppo_batch_h2d": ("transfer", "PPO 训练", "样本上传"),
    "ppo_forward_backward_step": ("learn", "PPO 训练", "前向与反向更新"),
    "ppo_metrics_readback": ("learn", "PPO 训练", "指标回读"),
    "ppo_snapshot_cpu": ("sync", "策略发布", "策略快照"),
    "ppo_snapshot_d2h": ("sync", "策略发布", "策略快照回传"),
    "ppo_install_cpu": ("sync", "策略发布", "加载新策略"),
    # Host-only stages in train.write_timeline().
    "schedule_decision": ("cpu", "在线调度", "决策与显存检查"),
    "role_switch": ("sync", "在线调度", "辅助卡切换"),
    "init": ("infer", "采集", "首次编码"),
    "act": ("cpu", "采集", "动作决策"),
    "step": ("sim", "采集", "仿真与通信"),
    "infer": ("infer", "采集", "观测编码"),
    "reset_infer": ("infer", "采集", "重置后编码"),
    "sample": ("replay", "回放池", "抽样与版本统计"),
    "learn": ("learn", "SAC 训练", "批次更新"),
    "ppo_update": ("learn", "PPO 训练", "小批次更新"),
    "ppo_sync": ("sync", "策略发布", "发布并加载策略"),
}


def _device(raw):
    pieces = raw.lower().strip().split("+")
    if all(p == "cpu" for p in pieces):
        return "CPU"
    if all(re.fullmatch(r"cuda:[0-9]+", p) for p in pieces):
        return "GPU " + "+".join(p[5:] for p in pieces)
    return "Host"


def _integer(row, key, default=""):
    value = row.get(key)
    return int(value) if value not in (None, "") else default


def _read(path, detailed):
    if not path.exists():
        return []
    events = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        if not {"start_s", "end_s"}.issubset(rows.fieldnames or ()):
            return []  # An aggregate cost table cannot be placed on a clock.
        for row in rows:
            phase = row["phase" if detailed else "stage"]
            start, end = float(row["start_s"])*1000, float(row["end_s"])*1000
            if not (math.isfinite(start) and math.isfinite(end) and start < end):
                raise ValueError(f"Invalid interval in {path}, line {rows.line_num}")
            kind, module, label = _PHASES.get(phase, ("cpu", "其他", phase))
            events.append(dict(device=_device(row["device"]) if detailed else "Host",
                               module=module, start_ms=start, end_ms=end, label=label,
                               cycle=_integer(row, "cycle"), group=_integer(row, "group"),
                               version=_integer(row, "version"),
                               bytes=_integer(row, "payload_bytes", 0), kind=kind, phase=phase))
    return sorted(events, key=lambda e: e["start_ms"])


def _versions(events, timeline, config):
    """Actor versions come from the collector, never from the nearest update."""
    behavior, published = {}, {}
    updates = defaultdict(list)
    for row in timeline:
        c, p, v = row["cycle"], row["phase"], row["version"]
        if v == "" or c == "":
            continue
        if p in ("act", "step", "infer", "init", "ppo_gae"):
            behavior[c] = v
        elif p == "ppo_sync":
            published[c] = v
        elif p in ("sample", "learn"):
            updates[c, p].append(row)

    ppo = config.get("algorithm") == "ppo" or any(e["phase"].startswith("ppo_") for e in events)
    size, envs = int(config.get("rollout_size") or 0), int(config.get("envs") or 0)
    snapshots = [e for e in events if e["phase"] == "policy_snapshot"]
    # SAC always takes one snapshot before training, then one per sync interval.
    # A clipped trace cannot be safely numbered in the absence of the first one.
    if snapshots and snapshots[0]["cycle"] == -1:
        for i, e in enumerate(snapshots):
            if e["version"] == "":
                e["version"] = i
    for e in events:
        p, c = e["phase"], e["cycle"]
        if c == "" or e["version"] != "":
            continue
        if p == "policy_snapshot" or p.endswith("_startup"):
            continue
        v = behavior.get(c, 0 if c == -1 else "")
        if ppo:
            if v == "" and size and envs:
                v = c*envs//size
            if p in ("ppo_snapshot_cpu", "ppo_snapshot_d2h", "ppo_install_cpu"):
                v = published.get(c, 0 if c == -1 else v+1 if v != "" else "")
        elif p.startswith("sac_") or p == "replay_sample":
            # One timeline interval per actual update, including burst drains.
            stage = "sample" if p == "replay_sample" else "learn"
            v = next((u["version"] for u in updates[c, stage]
                      if u["start_ms"] <= e["start_ms"] and e["end_ms"] <= u["end_ms"]), "")
        e["version"] = v


def _at(rows, i=0):
    return rows[i] if -len(rows) <= i < len(rows) else None


def _lanes(rows):
    lanes = defaultdict(list)
    for row in rows:
        lanes[row["device"]].append(row)
    return lanes


def _relations(events, detailed, config):
    blocks = defaultdict(lambda: defaultdict(list))
    snapshots = {}
    for e in events:
        if e["cycle"] == "" or e["group"] == "":
            continue  # Older costs lack pairable cycle/group IDs.
        blocks[e["cycle"], e["group"]][e["phase"]].append(e)
        if e["phase"] == "policy_snapshot" and e["version"] != "":
            snapshots[e["version"]] = e
    flows, seen = [], set()

    def edge(a, b, label, kind="dependency", n=0):
        if not a or not b or a["end_ms"] > b["start_ms"]:
            return
        pair = a["id"], b["id"]
        if pair in seen or a is b:
            return
        seen.add(pair)
        flows.append(dict(source=pair[0], target=pair[1], label=label, bytes=n, kind=kind))

    def event(c, phase):
        return _at(blocks.get((c, -1), {}).get(phase, ()))

    action = "cpu_residual" if detailed else "act"
    for (c, g), phases in blocks.items():
        if g < 0:
            continue
        act, following = event(c, action), event(c+1, action)
        gae = event(c, "ppo_gae")
        if not detailed:
            step = _at(phases["step"])
            obs = _at(phases["init" if c == -1 else "infer"])
            reset = _at(phases["reset_infer"])
            edge(act, step, "动作", "data")
            edge(step, obs, "观测", "data")
            edge(step, reset, "重置观测", "data")
            edge(reset or obs, following, "下一步状态", "data")
            edge(obs, gae, "本轮轨迹", "data")
            edge(obs, event(c, "sample"), "采集完成")
            continue

        # Each group's regular and reset observations arrive in that order.
        # Both can be ready BEFORE regular inference starts. Never use nearest
        # timestamps here. Match the pass index separately on each GPU.
        concat, features = phases["ipc_cpu_concat"], phases["cpu_image_features"]
        for merged, feat in zip(concat, features):
            edge(merged, feat, "图像", "data")
        sim = {p: _lanes(phases[p]) for p in (
            "sim_startup", "sim_step_input_h2d", "sim_physics_render",
            "sim_reset_input_h2d", "sim_reset", "sim_observation_d2h")}
        for device, observations in sim["sim_observation_d2h"].items():
            for i, output in enumerate(observations):
                if i > 1:
                    break
                op = "sim_reset" if i else "sim_startup" if c == -1 else "sim_physics_render"
                source = _at(sim[op][device])
                upload = _at(sim["sim_reset_input_h2d" if i else "sim_step_input_h2d"][device])
                if i == 0 and upload:
                    edge(act, upload, "动作", "data", upload["bytes"])
                edge(upload, source, "仿真输入")
                edge(source, output, "观测", "data", output["bytes"])
                # IPC send and recv frequently overlap. Use the completed join
                # as a consumer, never draw a fictitious send-to-recv interval.
                edge(output, _at(concat, i) or _at(features, i), "主存观测", "data")

        rgb = _lanes(phases["vla_rgb_h2d"])
        forward = _lanes(phases["vla_forward"])
        returned = _lanes(phases["vla_postprocess_d2h"])
        for device in sorted(rgb.keys() | forward.keys() | returned.keys()):
            for i in range(2):
                upload = _at(rgb[device], i)
                predict = _at(forward[device], i)
                result = _at(returned[device], i)
                if upload:
                    # uint8 uses the raw image. CPU pooling precedes upload,
                    # but its feature vector never goes to the frozen VLA.
                    if config.get("image_transfer") == "uint8":
                        edge(_at(features, i), upload, "原图就绪")
                    else:
                        edge(_at(features, i), upload, "浮点图像", "data", upload["bytes"])
                edge(upload, predict, "图像预处理")
                edge(predict, result, "基础动作", "data")
        # The reset state only feeds the next decision. SAC inserts the
        # pre-reset observation, and PPO bootstraps from it at time limits.
        outputs = [lane for lane in returned.values() if lane] or [features]
        for lane in outputs:
            obs = _at(lane)
            edge(obs, event(c, "replay_insert"), "后继状态", "data")
            edge(obs, gae, "本轮轨迹", "data")
        # A partial reset only selects some rows from each prediction shard.
        # Represent its group barrier once; no per-shard masks are logged.
        ready = max((lane[-1] for lane in outputs if lane),
                    key=lambda row: row["end_ms"], default=None)
        edge(ready, following, "组状态就绪")

    for (c, g), phases in blocks.items():
        if g != -1:
            continue
        gae = event(c, "ppo_gae")
        if not detailed:
            for sample, update in zip(phases["sample"], phases["learn"]):
                edge(sample, update, "训练批次", "data")
            edge(gae, _at(phases["ppo_update"]), "优势与回报", "data")
            sync = event(c, "ppo_sync")
            edge(_at(phases["ppo_update"], -1), sync, "完成本轮更新")
            first = event(c+1, action)
            if sync and first and sync["version"] != "" and sync["version"] == first["version"]:
                edge(sync, first, "新策略", "data")
            continue

        # A fresh insertion permits sampling but is not guaranteed to be drawn.
        edge(event(c, "replay_insert"), event(c, "replay_sample"), "写入完成")
        edge(gae, event(c, "ppo_minibatch_cpu"), "优势与回报", "data")
        for prefix, sample, train in (("sac", "replay_sample", "sac_critic"),
                                      ("ppo", "ppo_minibatch_cpu", "ppo_forward_backward_step")):
            batches = phases[prefix+"_batch_h2d"] or phases[prefix+"_batch_cpu"]
            for i, batch in enumerate(batches):
                edge(_at(phases[sample], i), batch, "训练批次", "data", batch["bytes"])
                # DataParallel is ONE joint timing span. No inferred P2P edges.
                edge(batch, _at(phases[train], i), "批次就绪")
        for critic, actor in zip(phases["sac_critic"], phases["sac_actor"]):
            edge(critic, actor, "价值更新完成")
        for policy in phases["policy_snapshot"]:
            # A burst can publish multiple versions during one SAC cycle.
            previous = next((u for u in reversed(phases["sac_target_and_loss_readback"])
                             if u["version"] != "" and u["version"]+1 == policy["version"]), None)
            edge(previous, policy, "本次更新完成")
        for install in phases["policy_install_cpu"]:
            edge(snapshots.get(install["version"]), install, "策略权重", "data", install["bytes"])
            edge(install, event(c, action), "策略就绪")
        snapshot = event(c, "ppo_snapshot_d2h") or event(c, "ppo_snapshot_cpu")
        install = event(c, "ppo_install_cpu")
        if snapshot:
            last = _at(phases["ppo_forward_backward_step"], -1)
            metrics = _at(phases["ppo_metrics_readback"], -1)
            edge(last, metrics, "最后一批")
            edge(metrics or last, snapshot, "完成本轮更新")
        if install:
            edge(snapshot, install, "策略权重", "data", install["bytes"])
            first = event(c+1, action)
            if first and install["version"] != "" and install["version"] == first["version"]:
                edge(install, first, "新策略", "data")
    return flows


def from_run(run: Path):
    """Return (events, flows) for a single training run; preserve negative startup times."""
    run = Path(run)
    config = {}
    for path in (run/"summary.json", run/"config.json"):
        if path.exists():
            config.update(json.loads(path.read_text(encoding="utf-8")))
    timeline = _read(run/"timeline.csv", False)
    events = _read(run/"costs.csv", True)
    detailed = bool(events)
    if detailed:
        _versions(events, timeline, config)
    elif timeline:
        events = timeline
    else:
        raise ValueError(f"No timed costs.csv or timeline.csv in {run}")
    for i, e in enumerate(events, 1):
        e["id"] = f"e{i}"
    flows = _relations(events, detailed, config)
    return [{k: e[k] for k in EVENT_FIELDS} for e in events], flows


def main():
    parser = argparse.ArgumentParser(description="导出主机墙钟时间线与依赖边")
    parser.add_argument("run", type=Path, metavar="RUN")
    parser.add_argument("out", type=Path, metavar="OUT_DIR")
    args = parser.parse_args()
    events, flows = from_run(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, fields, records in (("events.csv", EVENT_FIELDS, events),
                                      ("flows.csv", FLOW_FIELDS, flows)):
        with (args.out/filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    print(f"{len(events)} 个主机计时区间，{len(flows)} 条关联边，输出至 {args.out}")


if __name__ == "__main__":
    main()
