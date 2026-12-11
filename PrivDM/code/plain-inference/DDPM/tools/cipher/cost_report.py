"""Summarize complete formal paired costs without treating numeric agreement as a timing gate."""
import csv
import json
from statistics import median
from datetime import datetime
from matched_schedule import MATCHED_STEPS, PREVIOUS, TIMESTEPS
from run_operators import cases


def atomic(path,contents):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(contents,encoding="utf-8")
    tmp.replace(path)


def metrics(rows):
    fields={}
    for key in ("offline_s","key_server_B","key_client_B","comm_B","server_protocol_ms","client_protocol_ms",
                "protocol_ms","client_latency_ms"):
        values=[float(r[key]) for r in rows if r.get(key) not in (None,"")]
        if values:
            fields.update({key+"_median":median(values),key+"_min":min(values),key+"_max":max(values)})
    return fields


def summarize(folder,ends,ops):
    root=folder.parents[1]
    target = 3 * sum(len(variants) for _, variants, *_ in cases(root / "results/profile.json"))
    names=["DDPM2","FSSDM","G01","L4g08","A32d2_decoder"]
    e=[r for r in ends if r["purpose"]=="formal" and r["cost_state"]=="measured"
       and r["steps_requested"]==r["steps_observed"]==MATCHED_STEPS
       and r["implementation"] in names and r["rep"] in range(3)
       and (r["implementation"]=="DDPM2" or (r["timesteps"]==list(TIMESTEPS) and r["previous"]==list(PREVIOUS)))]
    e=list({(r["implementation"],r["rep"]):r for r in e}.values())
    o=[r for r in ops if r["purpose"]=="formal" and r["cost_state"]=="measured"]
    pilot=[r for r in ops if r["purpose"]=="validation" and r["cost_state"]=="measured"]
    now=datetime.now().astimezone().isoformat(timespec="seconds")
    state={"updated":now,"formal_end_to_end_complete":len(e),"formal_end_to_end_requested":15,
           "matched_formal_steps":MATCHED_STEPS,"matched_timesteps":TIMESTEPS,"matched_previous":PREVIOUS,
           "matched_formal_complete":sum(r["implementation"]!="DDPM2" for r in e),"matched_formal_requested":12,
           "formal_operators_complete":len(o),"formal_operators_requested":target,"pilot_operators_measured":len(pilot)}
    state["end_to_end_states"]=[{k:r.get(k) for k in ("implementation","steps_requested","rep","purpose","cost_state",
                                                       "comm_B","client_latency_ms","run_dir")} for r in ends]
    state["complete"]=len(e)==15 and len(o)==target
    state["queue_finished"]=(folder/"control/finished-at.txt").is_file()
    atomic(folder/"progress.json",json.dumps(state,ensure_ascii=False,indent=2)+"\n")
    groups={}
    for r in o:
        key=tuple(r[k] for k in ("operator","implementation","h","w","c","normalization_columns"))
        groups.setdefault(key,[]).append(r)
    path=folder/"operators_summary.csv"
    temp=path.with_suffix(".tmp")
    stat_fields=list(metrics([dict.fromkeys(("offline_s","key_server_B","key_client_B","comm_B","server_protocol_ms",
                                            "client_protocol_ms","protocol_ms","client_latency_ms"),1)]))
    with temp.open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.writer(file)
        writer.writerow(["operator","implementation","h","w","c","normalization_columns","n",*stat_fields])
        for key,rows in sorted(groups.items()):
            vals=metrics(rows)
            writer.writerow([*key,len(rows),*[vals.get(k,"") for k in stat_fields]])
    temp.replace(path)
    lines=["# SHARK/FSSDM 密文推理开销","",f"截至 {now}，正式端到端请求完成 {len(e)}/15，正式单算子测量完成 {len(o)}/{target}。"
           +"每项成本取自离线 DEALER 和通过回环 TCP 通信的 SERVER、CLIENT。","",
           "## 端到端实测","",
           "| 模型 | 采样器与步数 | 正式重复数 | 双向通信中位数 MiB | 客户端时延中位数 s（范围） |",
           "| --- | --- | ---: | ---: | ---: |"]
    activity={"offline":"离线制备","waiting_online":"等待在线测量时段","online":"在线推理"}
    running=[f"{r['implementation']} {r['steps_requested']} 步（{activity[r['cost_state']]}）"
             for r in ends if r["cost_state"] in activity]
    if running:
        lines[3:3]=["","当前端到端任务为"+"、".join(running)+"。"]
    for name in names:
        rows=[r for r in e if r["implementation"]==name]
        protocol="上游 DDPM 5 步" if name=="DDPM2" else f"冻结 DDIM {MATCHED_STEPS} 步"
        if rows:
            comm=median(r["comm_B"] for r in rows)/(1<<20)
            lat=[r["client_latency_ms"]/1000 for r in rows]
            lines.append(f"| {name} | {protocol} | {len(rows)}/3 | {comm:,.2f} | {median(lat):,.2f}（{min(lat):,.2f}–{max(lat):,.2f}） |")
        else: lines.append(f"| {name} | {protocol} | 0/3 | — | — |")
    grid=" → ".join(map(str,(*TIMESTEPS,PREVIOUS[-1])))
    lines+=["",f"四组方法对照各测 3 次。一次请求沿 {grid} 完成五次去噪，"
            "按顺序使用冻结策略的第 0、4、8、12、16 行（从 0 计数）。同一重复编号使用相同的初始噪声与类别。"]
    comparisons=[("FSSDM","G01"),("G01","L4g08"),("L4g08","A32d2_decoder"),("FSSDM","A32d2_decoder")]
    derived=[]
    for baseline,candidate in comparisons:
        base={r["rep"]:r for r in e if r["implementation"]==baseline}
        cand={r["rep"]:r for r in e if r["implementation"]==candidate}
        pairs=[(base[i],cand[i]) for i in sorted(base.keys() & cand.keys())
               if base[i]["input_sha256"] and base[i]["input_sha256"]==cand[i]["input_sha256"]]
        if pairs:
            def reduction(field):
                return 100*median((a[field]-b[field])/a[field] for a,b in pairs)
            derived.append(f"| {baseline} → {candidate} | {len(pairs)} | {reduction('comm_B'):+.2f}% | {reduction('client_latency_ms'):+.2f}% |")
    if derived:
        lines+=["","### 5 步配对开销变化","",
                "按相同重复编号和初始噪声摘要配对，显示各对相对降幅的中位数。正数表示候选开销下降。","",
                "| 基线 → 候选 | 已配对重复数 | 通信降幅 | 客户端时延降幅 |",
                "| --- | ---: | ---: | ---: |",*derived]
    observed=[r for r in ends if r["purpose"]=="validation" and r["cost_state"]=="measured"
              and r["timesteps"]==[951] and r["previous"]==[901]]
    if observed:
        lines+=["","### 历史单步联调（原 20 步网格）","",
                "切换步数之前，四组模型在原网格上从 951 更新至 901，两端各绑定 4 个物理核。下表仅汇总这次联调。","",
                "| 模型 | 双向通信 MiB | 客户端时延 s | DEALER 耗时 s | 两方密钥合计 GiB |",
                "| --- | ---: | ---: | ---: | ---: |"]
        for r in sorted(observed,key=lambda v:names.index(v["implementation"])):
            gib=(r["key_server_B"]+r["key_client_B"])/(1<<30)
            lines.append(f"| {r['implementation']} | {r['comm_B']/(1<<20):,.2f} | {r['client_latency_ms']/1000:,.2f} | {r['offline_s']:,.2f} | {gib:,.2f} |")
    lines+=["","## 单算子实测","",
            f"已逐项核对 {len(pilot)} 次真实张量形状联调的两端字节数。下表选择 28 × 28 × 32 的 SiLU。"
            +"有正式重复时展示已完成重复的中位数。","",
            "| 实现 | 测量批次 | 次数 | 双向通信 MiB | 客户端时延 ms |","| --- | --- | ---: | ---: | ---: |"]
    for v in ("native","s_secant","s_gate"):
        pick=lambda rows:[r for r in rows if (r["operator"],r["implementation"],r["h"],r["w"],r["c"])==("silu",v,28,28,32)]
        formal=pick(o)
        sample=formal or pick(pilot)
        if sample:
            n=len(sample)
            volume=median(r["comm_B"] for r in sample)/(1<<20)
            latency=median(r["client_latency_ms"] for r in sample)
            lines.append(f"| {v} | {'正式' if formal else '联调'} | {n} | {volume:.3f} | {latency:.2f} |")
    smoke=next((r for r in ends if r["purpose"]=="smoke"),None)
    if smoke:
        size=(int(smoke["key_client_B"])+int(smoke["key_server_B"]))/(1<<30)
        lines+=["",f"原版 DDPM2 的 1 步联调离线用时 {smoke['offline_s']} s，密钥合计 {size:.2f} GiB，"
                f"两方较大的上游 total_eval 为 {smoke['protocol_ms']/1000:.3f} s。客户端生成 28 × 28 JPEG。"]
    lines+=["","## 计量口径","",
            "双向通信取两端发送字节之和，并与对端接收计数逐项复核。对正式模型，请求时延从连接同步后、共享权重之前开始，到认证重构后结束。单算子时延包含等待和在线密钥读取。协议耗时扣除已记录的本地读密钥用时。",
            "",
            "上游 DDPM2 使用发布图及随机权重。四组 DDIM 对照使用冻结模型。两张 CSV 中，cost_state 为 measured 表示三方正常退出、输出完整且通信字节相互吻合。status 记录运行状态，q24_check 单列早期明文对照结果。正式端到端统计还核对实际完成步数，对四组 DDIM 逐步核对时间点。",
            "",
            "正式在线任务每端使用 16 个互不重叠的物理核。上游 DDPM2 与正式单算子的 DEALER 使用 24 核，四组 DDIM 对照的 DEALER 均使用 8 核。联调阶段部分任务共享磁盘，各次墙钟计时含当时的 I/O 等待。系统文件缓存沿用自然状态。",
            "",
            "四组对照的离线密钥成对分段保存在服务器本地，在线回读包含分段解压与管道传输。每次请求的离线和在线阶段顺序执行。完成后 record.json 记录两个原始密钥流的字节数、归档物理大小和读回校验。"]
    lines+=["","## 查看运行","",
            "服务器的 `fdm-cipher` 会话在 SSH 断开后继续运行。连接后默认显示 `status` 窗口，按 `Ctrl-b d` 可离开。","",
            "```powershell","ssh -t artifact-host 'bin/tmux attach -t fdm-cipher'","```","",
            "逐次请求见 [end_to_end.csv](end_to_end.csv)，逐次算子见 [operators.csv](operators.csv)，正式算子的中位数与范围见 [operators_summary.csv](operators_summary.csv)。"]
    atomic(folder/"summary.md","\n".join(lines)+"\n")
