"""R2 P3′：TTFT 与峰值显存 vs 轮数（PREREG_R2 §7）+ 写入步时延 vs 本轮 TTS 时长。

条件（同一张卡、同一 Qwen3-8B 实例）：
  C0-full  = Instruct 完整前缀每轮全量 prefill（无 prefix cache 的真实基线）；
  C0-cache = Instruct + HF 动态 KV（每轮只前向增量 = prefix cache 语义）；
  C9       = 最近 N token 滑窗 + 4 token attention sink（N = M + 短窗上限 128，KV 预算与 C7 同款）；
  C7       = 主臂 A：past = mem_{t-1}（M 槽）+ 短窗 + 问句；生成后写入步（挂 LoRA）更新 mem。
判据（描述性，不卡线）：C7 的 TTFT 与显存随轮数不增长（对照 C0-cache 显存线性增长）；
  写入步时延 ≤ 本轮回复 TTS 时长（按 4 字/s 估）。
用法: p3_latency.py --ckpt r2/runs/h1/best.pt --gpu 0 --out r2/results/r_p3.json
"""
import argparse, glob, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MP = "/cache/zhangjing/models/Qwen3-8B"
ROOT = "/cache/zhangjing/samantha"
ASSIST_TXT = "好的，我明白了，这个问题我记下来了，我们接着聊。"   # 固定回复（只测时延）


class LoRALinear(torch.nn.Module):
    enabled = True

    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.lora_a = torch.nn.Parameter(torch.zeros(r, base.in_features, dtype=base.weight.dtype))
        self.lora_b = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype))

    def forward(self, x):
        out = self.base(x)
        if type(self).enabled:
            out = out + (x @ self.lora_a.T) @ self.lora_b.T
        return out


def install_lora(model, r):
    import torch.nn as nn
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and any(k in name for k in
                                              ("q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj")):
            parent, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), attr, LoRALinear(mod, r).to(mod.weight.device))
            n += 1
    return n


def make_cache(model, keys, values):
    c = DynamicCache(config=model.config)
    for l in range(keys.shape[0]):
        c.layers[l].keys = keys[l]
        c.layers[l].values = values[l]
        c.layers[l].is_initialized = True
    return c


def render(tok, msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def msgs_turns(d, k):
    m = [{"role": "system", "content": d["system"]}]
    for t in d["turns"][:k]:
        m += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
    return m


def win_msgs(d, t):
    w = d["turns"][t - 1]
    # t == len(turns) 时无下一轮问句：固定占位（本脚本只测时延，问句内容不影响）
    q = d["turns"][t]["user"] if t < len(d["turns"]) else "我们接着聊。"
    return [{"role": "user", "content": w["user"]},
            {"role": "assistant", "content": w["assistant"]},
            {"role": "user", "content": q}]


def turn_seg_text(tok, d, t):
    tr = d["turns"][t]
    return tok.apply_chat_template([{"role": "user", "content": tr["user"]},
                                   {"role": "assistant", "content": tr["assistant"]}],
                                  add_generation_prompt=False, tokenize=False, enable_thinking=False)


def sync_time(fn, dev=0):
    torch.cuda.synchronize(dev); t0 = time.perf_counter()
    r = fn(); torch.cuda.synchronize(dev)
    return time.perf_counter() - t0, r


def fwd_last(m, ids, **kw):
    return m(input_ids=ids, logits_to_keep=1, **kw)


@torch.no_grad()
def write_seg(model, ids, wemb, mem_k=None, mem_v=None):
    """H1 同款写入步：past=mem，输入=本轮 token（位置 M..）+ M 写 token（位置 0..M-1）。"""
    LoRALinear.enabled = True
    M = wemb.shape[1]
    past = None if mem_k is None else make_cache(model, mem_k, mem_v)
    S = ids.shape[1]
    emb = model.get_input_embeddings()(ids)
    inputs = torch.cat([emb, wemb], 1)
    pos = torch.cat([torch.arange(M, M + S, device=ids.device),
                     torch.arange(M, device=ids.device)]).unsqueeze(0)
    o = model.model(inputs_embeds=inputs, position_ids=pos, past_key_values=past, use_cache=True)
    pc = o.past_key_values
    L = len(pc.layers)
    ks = torch.stack([pc.layers[l].keys[:, :, -M:] for l in range(L)])
    vs = torch.stack([pc.layers[l].values[:, :, -M:] for l in range(L)])
    return ks, vs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", default="1,2,5,10,20,50,100,200")
    ap.add_argument("--b0", action="store_true",
                    help="B0 模式（R24-3.3）：profile 槽第 0 段写入后冻结，零逐轮写入"
                         "（读出结构与 C7 完全相同，仅省去 write 步）")
    a = ap.parse_args()
    dev = a.gpu
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": dev}).eval()
    ck = torch.load(a.ckpt, map_location="cpu")
    M = ck["M"]
    install_lora(model, ck["lora_r"])
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data.copy_(ck["lora"][n].to(p.dtype))
    wtok = torch.nn.Parameter(ck["wtok"])
    wemb = wtok.to(dev).to(torch.bfloat16).unsqueeze(0)
    WIN = M + 128      # C9 滑窗 KV 预算（与 C7 同款：M 槽 + 短窗上限 128）
    print(f"ckpt M={M} lora_r={ck['lora_r']}, C9 window={WIN}+4 sink", flush=True)

    # 拼接长对话（v3 长对话按序接到 220 轮，长度真实）
    D = [json.loads(l) for f_ in sorted(glob.glob(f"{ROOT}/r2/data/v3_long_s*.jsonl")) for l in open(f_)]
    D = [d for d in D if len(d["turns"]) >= 30]
    big = dict(id=D[0]["id"], system=D[0]["system"], turns=[])
    for d in D:
        big["turns"] += d["turns"]
        if len(big["turns"]) >= 220:
            break
    print(f"big dialog: {len(big['turns'])} turns", flush=True)

    def reset_peak():
        torch.cuda.reset_peak_memory_stats(dev)

    with torch.no_grad():
        LoRALinear.enabled = False
        fwd_last(model, torch.tensor([[1]], device=dev))   # 预热

    res = dict(ckpt=a.ckpt, M=M, gpu=torch.cuda.get_device_name(dev), window=WIN, exp1=[])

    for N in [int(x) for x in a.turns.split(",")]:
        d = dict(big, turns=big["turns"][:N])
        row = dict(N=N)
        # --- C0-cache：动态 KV 逐轮增量 ---
        torch.cuda.empty_cache(); reset_peak()
        past, prev_len, tts = None, 0, []
        try:
            with torch.no_grad():
                for t in range(1, N + 1):
                    ids = tok(render(tok, msgs_turns(d, t)), add_special_tokens=False).input_ids
                    inc = ids[prev_len:]; prev_len = len(ids)
                    def run():
                        nonlocal past
                        o = fwd_last(model, torch.tensor([inc], device=dev),
                                     past_key_values=past, use_cache=True)
                        past = o.past_key_values
                        return int(o.logits[0, -1].argmax())
                    dt, _ = sync_time(run, dev); tts.append(dt)
                    a_ids = tok(ASSIST_TXT, add_special_tokens=False).input_ids  # 回复也进 KV
                    past = fwd_last(model, torch.tensor([a_ids], device=dev),
                                    past_key_values=past, use_cache=True).past_key_values
            row["c0_cache"] = dict(ttft_ms=1000 * sum(tts) / len(tts), ttft_last_ms=1000 * tts[-1],
                                   mem_gib=torch.cuda.max_memory_allocated(dev) / 2**30,
                                   kv_tokens=(past.get_seq_length() if past is not None else 0))
        except torch.OutOfMemoryError:
            row["c0_cache"] = dict(oom=True); torch.cuda.empty_cache()
        past = None   # R21-3 定位：c0_cache 末轮 past 若存活，会以 O(N) 大小污染后续 c9/c7 段的
                      # max_memory_allocated（探针实测 C7 自身 alloc/peak 200 轮恒定 15.27/15.33G）
        # --- C0-full：每轮全量 prefill ---
        torch.cuda.empty_cache(); reset_peak(); tts_f = []
        try:
            with torch.no_grad():
                for t in range(1, N + 1):
                    ids = tok(render(tok, msgs_turns(d, t)), add_special_tokens=False).input_ids
                    dt, _ = sync_time(lambda: int(fwd_last(model, torch.tensor([ids], device=dev))
                                                  .logits[0, -1].argmax()), dev)
                    tts_f.append(dt)
            row["c0_full"] = dict(ttft_ms=1000 * sum(tts_f) / len(tts_f), ttft_last_ms=1000 * tts_f[-1],
                                 mem_gib=torch.cuda.max_memory_allocated(dev) / 2**30)
        except torch.OutOfMemoryError:
            row["c0_full"] = dict(oom=True); torch.cuda.empty_cache()
        # --- C9：sink 4 + 最近 WIN token 滑窗 ---
        torch.cuda.empty_cache(); reset_peak(); tts_c9 = []
        try:
            with torch.no_grad():
                LoRALinear.enabled = False
                for t in range(1, N + 1):
                    full = tok(render(tok, msgs_turns(d, t)), add_special_tokens=False).input_ids
                    w = full if len(full) <= WIN else full[:4] + full[-(WIN - 4):]
                    dt, _ = sync_time(lambda: int(fwd_last(model, torch.tensor([w], device=dev))
                                                  .logits[0, -1].argmax()), dev)
                    tts_c9.append(dt)
            row["c9"] = dict(ttft_ms=1000 * sum(tts_c9) / len(tts_c9), ttft_last_ms=1000 * tts_c9[-1],
                             mem_gib=torch.cuda.max_memory_allocated(dev) / 2**30,
                             kv_tokens=min(len(full), WIN))
        except torch.OutOfMemoryError:
            row["c9"] = dict(oom=True); torch.cuda.empty_cache()
        # --- C7：mem + 短窗；写入步单独计时（对 TTS） ---
        torch.cuda.empty_cache(); reset_peak(); tts_c7, w_ms, tts_dur = [], [], []
        try:
            with torch.no_grad():
                sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=dev)
                mem_k, mem_v = write_seg(model, sys_ids, wemb)
                for t in range(1, N + 1):
                    pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                      device=dev)
                    def run7(mk=mem_k, mv=mem_v, p=pi):
                        LoRALinear.enabled = False
                        c = make_cache(model, mk, mv)
                        return int(fwd_last(model, p, past_key_values=c).logits[0, -1].argmax())
                    dt, _ = sync_time(run7, dev); tts_c7.append(dt)
                    # 写入步：本轮整轮（真实回复文本，其字数决定 TTS 时长）；B0 模式冻结——零逐轮写入
                    if a.b0:
                        w_ms.append(0.0)
                    else:
                        seg = torch.tensor([tok(turn_seg_text(tok, d, t - 1), add_special_tokens=False).input_ids],
                                           device=dev)
                        dw, _ = sync_time(lambda s=seg, k=mem_k, v=mem_v: write_seg(model, s, wemb, k, v), dev)
                        w_ms.append(1000 * dw)
                        mem_k, mem_v = write_seg(model, seg, wemb, mem_k, mem_v)
                    tts_dur.append(len(d["turns"][t - 1]["assistant"]) / 4.0 * 1000)  # 4 字/s
                row["c7"] = dict(ttft_ms=1000 * sum(tts_c7) / len(tts_c7), ttft_last_ms=1000 * tts_c7[-1],
                                 write_ms_per_turn=sum(w_ms) / len(w_ms),   # 单轮写入耗时（R21 口径；原 write_ms 多乘 1000，作废）
                                 write_last_ms=w_ms[-1],
                                 tts_last_ms=tts_dur[-1],
                                 write_le_tts=bool(w_ms[-1] <= tts_dur[-1]),
                                 mem_gib=torch.cuda.max_memory_allocated(dev) / 2**30,
                                 mem_alloc_gib=torch.cuda.memory_allocated(dev) / 2**30,  # 稳态活张量（区分峰值/碎片伪影）
                                 kv_tokens=M + pi.shape[1])   # 真实 KV 占用：M 槽 + 短窗（构造性常量）
        except torch.OutOfMemoryError:
            row["c7"] = dict(oom=True); torch.cuda.empty_cache()
        res["exp1"].append(row)
        f = lambda k: "OOM" if "oom" in row[k] else f"{row[k]['ttft_last_ms']:.1f}ms/{row[k]['mem_gib']:.1f}G"
        print(f"N={N}: C0-cache {f('c0_cache')}  C0-full {f('c0_full')}  "
              f"C9 {f('c9')}  C7 {f('c7')}", flush=True)

    # 增长判定：C7 与 C0-cache 的 ttft/mem 随 N 的斜率（log-log）
    import numpy as np
    def slope(key, field="ttft_last_ms"):
        rows = [r for r in res["exp1"] if "oom" not in r[key] and field in r[key]]
        if len(rows) < 3:
            return None
        x = np.log10(np.array([r["N"] for r in rows], dtype=float))
        y = np.log10(np.array([r[key][field] for r in rows]) + 1e-6)
        return float(np.polyfit(x, y, 1)[0])
    res["slope"] = dict(c7_ttft=slope("c7"), c9_ttft=slope("c9"), c0_cache_ttft=slope("c0_cache"),
                        c0_cache_mem=slope("c0_cache", "mem_gib"), c7_mem=slope("c7", "mem_gib"),
                        # KV token 数不受分配器峰值/权重基数干扰：C0-cache 线性涨、C7 构造性常数
                        c0_cache_kv=slope("c0_cache", "kv_tokens"), c7_kv=slope("c7", "kv_tokens"))
    ok_ttft = res["slope"]["c7_ttft"] is not None and res["slope"]["c7_ttft"] < 0.10 * max(
        1e-3, res["slope"]["c0_cache_ttft"] or 0)
    # mem 判定改用 KV token 斜率（mem_gib 含 15.4G 权重基数，log-log 斜率对线性 KV 增长不敏感）
    ok_mem = res["slope"]["c7_kv"] is not None and res["slope"]["c7_kv"] < 0.10 * max(
        1e-3, res["slope"]["c0_cache_kv"] or 0)
    ok_write = all("oom" not in r["c7"] for r in res["exp1"]) and \
        all(r["c7"]["write_le_tts"] for r in res["exp1"] if "oom" not in r["c7"])
    res["pass_p3"] = dict(ttft_flat=bool(ok_ttft), mem_flat=bool(ok_mem), write_le_tts=bool(ok_write))
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("DONE ->", a.out, json.dumps(res["pass_p3"]), flush=True)


if __name__ == "__main__":
    main()
