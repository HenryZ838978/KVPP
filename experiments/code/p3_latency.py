"""Samantha P3：TTFT 与显存随轮数曲线（C0 vs C2）+ 边说边想流式时延（PREREG §6，同一张 4090）。

实验 1（TTFT/显存 vs 轮数 N∈{1,2,5,10,20,50,100,200}，长对话拼接）：
  C0-cache  = Instruct + HF 动态 KV cache（每轮只前向增量 token = prefix cache 语义）；
  C0-full   = Instruct 无 cache（每轮全量 prefill，无 prefix cache 的真实基线）；
  C2        = base + router + 短窗（历史只进矩阵状态：每轮把该轮 user+assistant 段
               前向取层 L/2+3L/4 特征 → DeltaWrite(initial_state=S) 增量；TTFT = 短窗前向+首 token）。
实验 2（边说边想）：单轮用户话按 5 token/块（≈200ms ASR 块）流式：每块 base 前向（不累积 KV，
  与 GOAL §3 P3 定义一致）+ dw 增量更新 S；测每块时延（预算 200ms）与用户说完后首 token 时延；
  对照 C0-cache（用户说完才 prefill 用户话）与 C0-full。
判据（PREREG §6，描述性）：C2 的 TTFT 斜率 < C0 的 10%。
用法: python p3_latency.py --fam qwen25 --gpu 0 --out runs/p3/latency_qwen25.json
"""
import argparse, glob, json, os, sys, time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_g2v2 import Bottleneck, DeltaWrite, ReadProj, TrainHooks, prefix_ids_bs, text_base

M = "/cache/zhangjing/models"
FAM = {
    "qwen25": dict(base=f"{M}/Qwen2.5-7B", inst=f"{M}/Qwen2.5-7B-Instruct",
                   g2="runs/g2v3_qwen25_ftest_clean", g1="runs/g1_train_ft"),
}
HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"
ASSIST_TXT = "好的，我明白了，这个问题我记下来了，我们接着聊。"   # 固定回复（只测时延）

def msgs_inst_turns(d, k):
    """Instruct 完整前缀（前 k 轮 + 生成提示）。"""
    m = [{"role": "system", "content": d["system"]}]
    for t in d["turns"][:k]:
        m += [{"role": "user", "content": t["user"]},
              {"role": "assistant", "content": t["assistant"]}]
    return m

def sync_time(fn, dev):
    torch.cuda.synchronize(dev); t0 = time.perf_counter()
    r = fn(); torch.cuda.synchronize(dev)
    return time.perf_counter() - t0, r

def fwd_last(m, ids, **kw):
    try:
        return m(input_ids=ids, logits_to_keep=1, **kw)
    except TypeError:
        return m(input_ids=ids, num_logits_to_keep=1, **kw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", default="qwen25", choices=list(FAM))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpu_i", type=int, default=None,
                    help="Instruct 模型所在卡（两台 7B bf16 ≈30G 装不进一张 4090，默认=--gpu 时会 OOM）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", default="1,2,5,10,20,50,100,200")
    ap.add_argument("--heads", type=int, default=8); ap.add_argument("--dk", type=int, default=128)
    ap.add_argument("--rank", type=int, default=256)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"
    gi = a.gpu_i if a.gpu_i is not None else a.gpu               # inst 卡号
    dev_i = f"cuda:{gi}"
    f = FAM[a.fam]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(f["base"])
    base = AutoModelForCausalLM.from_pretrained(f["base"], dtype=torch.bfloat16,
                                                device_map={"": a.gpu}).eval()
    L = len(base.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    dim = base.config.hidden_size
    hist_layers = [L // 2, 3 * L // 4]

    tok_i = AutoTokenizer.from_pretrained(f["inst"])
    mi = AutoModelForCausalLM.from_pretrained(f["inst"], dtype=torch.bfloat16,
                                              device_map={"": dev_i}).eval()

    ck = torch.load(f"{f['g2']}/nets.pt", map_location="cpu")
    dw = DeltaWrite(2 * dim, a.heads, a.dk, a.dk, decay="none")
    dw.load_state_dict(ck["dw"]); dw.to(dev).float().eval()
    rp = nn.ModuleList([ReadProj(dim, a.heads, a.dk, a.dk) for _ in layers])
    rp.load_state_dict(ck["rp"]); rp.to(dev).float().eval()
    fnet = nn.ModuleList([Bottleneck(dim, a.rank) for _ in layers])
    fnet.load_state_dict(torch.load(f"{f['g1']}/nets_best.pt", map_location="cpu"))
    fnet.to(dev).float().eval()
    nets = {l: (lambda h, S, i=i: fnet[i](h) + rp[i](h, S)) for i, l in enumerate(layers)}
    hooks = TrainHooks(base, nets)
    buf = {ly: [] for ly in hist_layers}
    for ly in hist_layers:
        base.model.layers[ly].register_forward_hook(
            (lambda b: lambda mod, inp, out: b.append(out[0] if isinstance(out, tuple) else out))(buf[ly]))

    # 拼接长对话（v2 长对话按序接到目标轮数；文本语义不重要，长度真实）
    D = [json.loads(l) for f_ in sorted(glob.glob("data/v2_long*.jsonl")) for l in open(f_)]
    D = [d for d in D if len(d["turns"]) >= 30]
    big = dict(id=D[0]["id"], system=D[0]["system"], turns=[])
    for d in D:
        big["turns"] += d["turns"]
        if len(big["turns"]) >= 220: break

    def reset_peak():
        torch.cuda.reset_peak_memory_stats(a.gpu); torch.cuda.reset_peak_memory_stats(gi)

    with torch.no_grad():   # 预热：首次 CUDA 调用（模型/内核初始化）不计入 N=1 读数
        fwd_last(mi, torch.tensor([[1]], device=dev_i))
        fwd_last(base, torch.tensor([[1]], device=dev))

    res = dict(fam=a.fam, gpu=torch.cuda.get_device_name(a.gpu), gpu_i=gi, exp1=[], exp2={})

    # ---------- 实验 1：TTFT / 显存 vs 轮数 ----------
    for N in [int(x) for x in a.turns.split(",")]:
        d = dict(big, turns=big["turns"][:N])
        # --- C0-cache：动态 KV，逐轮增量 ---
        torch.cuda.empty_cache(); reset_peak()
        past = None; prev_len = 0; tts = []
        try:
            with torch.no_grad():
                for t in range(1, N + 1):
                    txt = tok_i.apply_chat_template(msgs_inst_turns(d, t), add_generation_prompt=True,
                                                    tokenize=False, enable_thinking=False)
                    ids = tok_i(txt, add_special_tokens=False).input_ids
                    inc = ids[prev_len:]; prev_len = len(ids)
                    def run():
                        nonlocal past
                        o = fwd_last(mi, torch.tensor([inc], device=dev_i), past_key_values=past, use_cache=True)
                        past = o.past_key_values; return int(o.logits[0, -1].argmax())
                    dt, _ = sync_time(run, dev_i); tts.append(dt)
                    a_ids = tok_i(ASSIST_TXT, add_special_tokens=False).input_ids   # 回复也进 KV
                    o = fwd_last(mi, torch.tensor([a_ids], device=dev_i), past_key_values=past, use_cache=True)
                    past = o.past_key_values
            mem_cache = torch.cuda.max_memory_allocated(gi) / 2**30
        except torch.OutOfMemoryError:   # KV 随轮数线性增长，24G 卡装不下本身就是读数
            tts = None; mem_cache = None; past = None
            torch.cuda.empty_cache()
        # --- C0-full：每轮全量 prefill ---
        torch.cuda.empty_cache(); reset_peak(); tts_f = []
        try:
            with torch.no_grad():
                for t in range(1, N + 1):
                    txt = tok_i.apply_chat_template(msgs_inst_turns(d, t), add_generation_prompt=True,
                                                    tokenize=False, enable_thinking=False)
                    ids = tok_i(txt, add_special_tokens=False).input_ids
                    dt, _ = sync_time(lambda: int(fwd_last(mi, torch.tensor([ids], device=dev_i))
                                                  .logits[0, -1].argmax()), dev_i)
                    tts_f.append(dt)
            mem_full = torch.cuda.max_memory_allocated(gi) / 2**30
        except torch.OutOfMemoryError:
            tts_f = None; mem_full = None
            torch.cuda.empty_cache()
        # --- C2：历史进矩阵状态（每轮增量 dw），TTFT = 短窗前向 + 首 token ---
        torch.cuda.empty_cache(); reset_peak(); tts_c2 = []
        S = None
        head_ids = tok(HEADER + "【背景资料】\n" + d["system"] + "\n\n",
                       add_special_tokens=True).input_ids
        try:
            with torch.no_grad():
                for t in range(1, N + 1):
                    tu = d["turns"][t - 1]
                    seg_ids = tok(f"用户：{tu['user']}\nSamantha：{tu['assistant']}\n",
                                  add_special_tokens=False).input_ids
                    new = head_ids + seg_ids if t == 1 else seg_ids   # 每 token 只前向一次
                    for b in buf.values(): b.clear()
                    base(input_ids=torch.tensor([new], device=dev))
                    h = torch.cat([b[0][0] for b in buf.values()], -1)
                    S = dw(h.float(), initial_state=S)
                    # 短窗 = HEADER + 当前轮 user（历史不进 KV）
                    pfx = tok(HEADER + f"用户：{tu['user']}\nSamantha：",
                              add_special_tokens=True).input_ids
                    p = len(pfx)
                    hooks.S = S; hooks.sl = slice(p - 1, p)
                    def run2():
                        o = fwd_last(base, torch.tensor([pfx], device=dev), use_cache=False)
                        return int(o.logits[0, -1].argmax())
                    dt, _ = sync_time(run2, dev); tts_c2.append(dt)
                    hooks.sl = None; hooks.S = None
            mem_c2 = torch.cuda.max_memory_allocated(a.gpu) / 2**30
        except torch.OutOfMemoryError:
            tts_c2 = None; mem_c2 = None
            torch.cuda.empty_cache()
        def cond(tts, mem):
            return (dict(oom=True) if tts is None else
                    dict(ttft_ms=1000 * sum(tts) / len(tts),
                         ttft_last_ms=1000 * tts[-1], mem_gib=mem))
        res["exp1"].append(dict(N=N, c0_cache=cond(tts, mem_cache),
                                c0_full=cond(tts_f, mem_full),
                                c2=cond(tts_c2, mem_c2)))
        fmt = lambda t_, m_: "OOM" if t_ is None else f"{1000*t_[-1]:.1f}ms/{m_:.1f}G"
        print(f"N={N}: C0-cache {fmt(tts, mem_cache)}  "
              f"C0-full {fmt(tts_f, mem_full)}  C2 {fmt(tts_c2, mem_c2)}", flush=True)

    # 斜率比（C2 vs C0-cache，log-log 对 N 回归；OOM 的点剔除）
    import numpy as np
    def slope(key, other=None):
        rows = [r for r in res["exp1"] if "ttft_ms" in r[key] and (other is None or "ttft_ms" in r[other])]
        if len(rows) < 3: return None
        x = np.log10(np.array([r["N"] for r in rows], dtype=float))
        y = np.log10(np.array([r[key]["ttft_ms"] for r in rows]) + 1e-6)
        return float(np.polyfit(x, y, 1)[0])
    s_c2 = slope("c2", "c0_cache"); s_c0 = slope("c0_cache", "c2"); s_c0f = slope("c0_full")
    res["slope"] = dict(c2=s_c2, c0_cache=s_c0, c0_full=s_c0f,
                       c2_over_c0=(s_c2 / s_c0 if s_c2 is not None and s_c0 else None),
                       pass_p3=bool(s_c2 is not None and s_c0 is not None and s_c2 < 0.10 * s_c0))

    # ---------- 实验 2：边说边想（单轮用户话流式） ----------
    user_txt = big["turns"][30]["user"]
    uids = tok("\n" + user_txt, add_special_tokens=False).input_ids
    CH = 5                                                  # 5 token/块 ≈ 200ms ASR 块
    blocks = [uids[i:i + CH] for i in range(0, len(uids), CH)]
    torch.cuda.empty_cache(); reset_peak()
    S = None; block_ms = []
    with torch.no_grad():
        for b_ in blocks:
            for b in buf.values(): b.clear()
            dt, _ = sync_time(lambda b_=b_: base(input_ids=torch.tensor([b_], device=dev)), dev)
            h = torch.cat([b[0][0] for b in buf.values()], -1)
            S = dw(h.float(), initial_state=S)
            block_ms.append(1000 * dt)
    # 用户说完：C2 首 token（短窗 + 注入）
    pfx = prefix_ids_bs(tok, dict(id=big["id"], system=big["system"],
                                  turns=[dict(user="", assistant="")], final_user=""))
    # 短窗 = 最后上下文（用户话已流式进状态，短窗含 HEADER+当前问）
    pfx = tok(HEADER + f"用户：{user_txt}\nSamantha：", add_special_tokens=True).input_ids
    p = len(pfx)
    hooks.S = S; hooks.sl = slice(p - 1, p)
    with torch.no_grad():
        dt_c2, _ = sync_time(lambda: int(fwd_last(base, torch.tensor([pfx], device=dev))
                                          .logits[0, -1].argmax()), dev)
    hooks.sl = None; hooks.S = None
    # 对照 C0-full：用户说完才 prefill（system+31 轮历史+当前问，无 cache）
    txt = tok_i.apply_chat_template(msgs_inst_turns(big, 31) + [{"role": "user", "content": user_txt}],
                                    add_generation_prompt=True, tokenize=False, enable_thinking=False)
    ids = tok_i(txt, add_special_tokens=False).input_ids
    with torch.no_grad():
        dt_c0f, _ = sync_time(lambda: int(fwd_last(mi, torch.tensor([ids], device=dev_i))
                                           .logits[0, -1].argmax()), dev_i)
    res["exp2"] = dict(user_tokens=len(uids), n_blocks=len(blocks), block_ms=block_ms,
                      block_budget_ms=200, block_mean_ms=sum(block_ms) / len(block_ms),
                      ttft_after_done_c2_ms=1000 * dt_c2, ttft_after_done_c0_full_ms=1000 * dt_c0f,
                      mem_gib=torch.cuda.max_memory_allocated(a.gpu) / 2**30)
    print(json.dumps(res["exp2"], indent=1, ensure_ascii=False), flush=True)

    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"DONE -> {a.out}", flush=True)

if __name__ == "__main__":
    main()
