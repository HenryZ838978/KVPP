"""R2 P3′ 补做：边说边想（流式块 KV）——验收退回 P1 项（GOAL_R2 §6.4 / PREREG_R2 §7）。

B0 形态：past = mem_0（h0 ckpt 的 profile 槽，M=64，无逐轮写入）+ 短窗 + 模板头
（预前向，不计时——上一轮回复播放期间即已知），用户话按 CH=5 token/块（≈200ms ASR 块）
流式追加进**本轮** KV（轮末即弃），说完后只需前向模板尾 → 首 token。
对照（同一对话、同一轮、同一用户话，配对）：
  c0_cache       = C0-cache 说完才增量 prefill（canonical 基线：无流式，ASR 终稿在说完时才可用）；
  c0_cache_stream= C0-cache 也能流式时的上界（每块增量进 prefix cache——注意其 past 随轮数增长）；
  c0_full        = 无 cache 全量 prefill。
沿用户话 token 长度 L 扫（按 train/val 长对话真实用户话选样；test_v3 的 id 一律排除），
另含固定读数（R1 口径移植：拼接长对话第 30 轮用户话）与 N=200 深度点（块成本随深度）。
判读（描述性，PREREG §7 不卡线）：块前向 ≤ 200ms 预算；说完后首 token vs C0-cache。
用法: $PY -I r2/code/p3_stream.py --gpu 0 --out r2/results/r_p3_stream_b0.json
"""
import argparse, glob, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3_latency import (LoRALinear, install_lora, make_cache, render, write_seg,
                        sync_time, fwd_last, MP, ROOT)
from transformers import AutoModelForCausalLM, AutoTokenizer

CH = 5                # 5 token/块 ≈ 200ms ASR 块（R1 exp2 同款）
BUDGET_MS = 200.0
TARGETS = [8, 16, 32, 64, 128]      # 用户话 token 长度扫档（实际取到最近的真实话语）


def split_inc(tok, user_txt):
    """渲染单条 user 消息 + generation prompt，按 offsets 切成 语音 token / 尾 token。"""
    txt = render(tok, [{"role": "user", "content": user_txt}])
    c0 = txt.index(user_txt)
    enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc.input_ids, enc.offset_mapping
    e = max(i for i, (a, b) in enumerate(offs) if a < c0 + len(user_txt)) + 1
    return ids[:e], ids[e:]


def b0_pre_ids(tok, d, t, user_txt):
    """B0 预前向段：短窗（上一轮）+ <|im_start|>user\\n（说完上句回复即已知，不计时）。"""
    w = d["turns"][t - 1]
    full = render(tok, [{"role": "user", "content": w["user"]},
                        {"role": "assistant", "content": w["assistant"]},
                        {"role": "user", "content": user_txt}])
    c0 = full.rindex(user_txt)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc.offset_mapping
    s = next(i for i, (a, b) in enumerate(offs) if b > c0)
    return enc.input_ids[:s]


def hist_ids(tok, d, t):
    """C0 前缀：system + 前 t 轮完整历史（进 prefix cache，不计时）。"""
    m = [{"role": "system", "content": d["system"]}]
    for tt in d["turns"][:t]:
        m += [{"role": "user", "content": tt["user"]},
              {"role": "assistant", "content": tt["assistant"]}]
    txt = tok.apply_chat_template(m, add_generation_prompt=False, tokenize=False,
                                  enable_thinking=False)
    return tok(txt, add_special_tokens=False).input_ids


def run_b0(model, tok, d, t, wemb, dev):
    """B0 边说边想：mem + [短窗+头 预前向] + 块流式（计时/对预算）+ 尾（= 说完后首 token）。"""
    user_txt = d["turns"][t]["user"]
    sp_ids, tail_ids = split_inc(tok, user_txt)
    pre_ids = b0_pre_ids(tok, d, t, user_txt)
    sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=dev)
    mem_k, mem_v = write_seg(model, sys_ids, wemb)          # mem_0：profile 槽一次性写入
    LoRALinear.enabled = False
    cache = make_cache(model, mem_k, mem_v)
    blocks = [sp_ids[i:i + CH] for i in range(0, len(sp_ids), CH)]
    block_ms = []
    with torch.no_grad():
        cache = fwd_last(model, torch.tensor([pre_ids], device=dev), past_key_values=cache,
                         use_cache=True).past_key_values      # 预前向（不计时）
        for b in blocks:
            def fw(b=b):
                nonlocal cache
                o = fwd_last(model, torch.tensor([b], device=dev),
                             past_key_values=cache, use_cache=True)
                cache = o.past_key_values
            dt, _ = sync_time(fw, dev)
            block_ms.append(1000 * dt)
        def ft():
            o = fwd_last(model, torch.tensor([tail_ids], device=dev),
                         past_key_values=cache, use_cache=True)
            return int(o.logits[0, -1].argmax())
        dt, tok1 = sync_time(ft, dev)
    return dict(user_tokens=len(sp_ids), n_blocks=len(blocks), block_ms=block_ms,
                block_mean_ms=sum(block_ms) / len(block_ms), block_max_ms=max(block_ms),
                ttft_after_done_ms=1000 * dt, first_token=tok1,
                kv_tokens=cache.get_seq_length())


def run_c0_cache(model, tok, d, t, dev, stream=False):
    """C0-cache：历史进 prefix cache（不计时）；stream=False 说完才增量 prefill（基线），
    stream=True 每块增量进 cache（基线上界——past 随轮数增长，块成本随深度上升）。"""
    user_txt = d["turns"][t]["user"]
    sp_ids, tail_ids = split_inc(tok, user_txt)
    with torch.no_grad():
        past = fwd_last(model, torch.tensor([hist_ids(tok, d, t)], device=dev),
                        use_cache=True).past_key_values
        if not stream:
            def ft():
                o = fwd_last(model, torch.tensor([sp_ids + tail_ids], device=dev),
                             past_key_values=past, use_cache=True)
                return int(o.logits[0, -1].argmax())
            dt, tok1 = sync_time(ft, dev)
            return dict(user_tokens=len(sp_ids), ttft_after_done_ms=1000 * dt,
                        first_token=tok1, kv_tokens=past.get_seq_length() + len(sp_ids))
        block_ms = []
        blocks = [sp_ids[i:i + CH] for i in range(0, len(sp_ids), CH)]
        for b in blocks:
            def fw(b=b):
                nonlocal past
                o = fwd_last(model, torch.tensor([b], device=dev),
                             past_key_values=past, use_cache=True)
                past = o.past_key_values
            dt, _ = sync_time(fw, dev)
            block_ms.append(1000 * dt)
        def ft():
            o = fwd_last(model, torch.tensor([tail_ids], device=dev),
                         past_key_values=past, use_cache=True)
            return int(o.logits[0, -1].argmax())
        dt, tok1 = sync_time(ft, dev)
        r = dict(user_tokens=len(sp_ids), n_blocks=len(blocks),
                 block_mean_ms=sum(block_ms) / len(block_ms), block_max_ms=max(block_ms),
                 ttft_after_done_ms=1000 * dt, first_token=tok1,
                 kv_tokens=past.get_seq_length())
        past = None     # 坑 10：段末释放 past，避免 O(N) 残留污染后续显存读数
        return r


def run_c0_full(model, tok, d, t, dev):
    """C0-full：说完后全量 prefill（无 cache）。"""
    user_txt = d["turns"][t]["user"]
    sp_ids, tail_ids = split_inc(tok, user_txt)
    ids = hist_ids(tok, d, t) + sp_ids + tail_ids
    with torch.no_grad():
        def ft():
            o = fwd_last(model, torch.tensor([ids], device=dev), use_cache=True)
            return int(o.logits[0, -1].argmax())
        dt, tok1 = sync_time(ft, dev)
    return dict(user_tokens=len(sp_ids), ttft_after_done_ms=1000 * dt, first_token=tok1,
                prompt_tokens=len(ids))


def cond_peak(dev, fn):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    r = fn()
    r["mem_gib"] = torch.cuda.max_memory_allocated(dev) / 2**30
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/r2/runs/h0/ckpt.pt")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default=f"{ROOT}/r2/results/r_p3_stream_b0.json")
    a = ap.parse_args()
    dev = a.gpu
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": dev}).eval()
    ck = torch.load(a.ckpt, map_location="cpu")
    M = ck["M"]
    install_lora(model, ck["lora_r"])
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data.copy_(ck["lora"][n].to(p.dtype))
    wemb = torch.nn.Parameter(ck["wtok"]).to(dev).to(torch.bfloat16).unsqueeze(0)
    print(f"ckpt M={M} lora_r={ck['lora_r']}  CH={CH} token/块, budget={BUDGET_MS}ms", flush=True)

    # 数据：train/val 长对话（split_v3 规则 id%10：0=test_v3 排除、5=val、其余 train；只测时延也守冻结）
    D = [json.loads(l) for f_ in sorted(glob.glob(f"{ROOT}/r2/data/v3_long_s*.jsonl"))
         for l in open(f_)]
    D = [d for d in D if d["id"] % 10 != 0 and len(d["turns"]) >= 30]
    print(f"train/val long dialogs (>=30 turns): {len(D)}", flush=True)
    big = dict(id=D[0]["id"], system=D[0]["system"], turns=[])     # R1 口径：拼接长对话
    for d in D:
        big["turns"] += d["turns"]
        if len(big["turns"]) >= 220:
            break
    print(f"big dialog: {len(big['turns'])} turns", flush=True)

    with torch.no_grad():
        LoRALinear.enabled = False
        fwd_last(model, torch.tensor([[1]], device=dev))           # 预热

    def full_row(d, t, tag):
        row = dict(tag=tag, did=d["id"], turn=t)
        row["b0"] = cond_peak(dev, lambda: run_b0(model, tok, d, t, wemb, dev))
        row["c0_cache"] = cond_peak(dev, lambda: run_c0_cache(model, tok, d, t, dev))
        row["c0_cache_stream"] = cond_peak(dev, lambda: run_c0_cache(model, tok, d, t, dev, stream=True))
        try:
            row["c0_full"] = cond_peak(dev, lambda: run_c0_full(model, tok, d, t, dev))
        except torch.OutOfMemoryError:
            row["c0_full"] = dict(oom=True); torch.cuda.empty_cache()
        f = row["b0"]
        print(f"[{tag}] did={d['id']} t={t} L={f['user_tokens']}tk/{f['n_blocks']}blk "
              f"blk_mean={f['block_mean_ms']:.1f}ms(max {f['block_max_ms']:.1f}) "
              f"after-done: B0 {f['ttft_after_done_ms']:.1f} / C0c {row['c0_cache']['ttft_after_done_ms']:.1f} "
              f"/ C0c-str {row['c0_cache_stream']['ttft_after_done_ms']:.1f} / "
              f"C0f {row['c0_full'].get('ttft_after_done_ms', 'OOM')}", flush=True)
        return row

    # --- 按用户话长度选样（真实话语，turn>=10 保深度） ---
    cands = []
    for d in D:
        for t in range(10, len(d["turns"]) - 1):
            L = len(tok(d["turns"][t]["user"], add_special_tokens=False).input_ids)
            cands.append((L, d["id"], t))
    rows = []
    for tgt in TARGETS:
        L, did, t = min(cands, key=lambda c: (abs(c[0] - tgt), -c[2]))
        d = next(x for x in D if x["id"] == did)
        rows.append(full_row(d, t, f"L{tgt}"))
    # --- 固定读数（R1 exp2 移植：拼接对话第 30 轮） + N=200 深度点 ---
    rows.append(full_row(big, 30, "r1_port_d30"))
    rows.append(full_row(big, 199, "depth200"))

    res = dict(ckpt=a.ckpt, M=M, CH=CH, block_budget_ms=BUDGET_MS,
               gpu=torch.cuda.get_device_name(dev), rows=rows)
    # 汇总判读（描述性）：块预算 / 说完后首 token 的长度响应
    import numpy as np
    sweep = [r for r in rows if r["tag"].startswith("L")]
    x = np.log10(np.array([r["b0"]["user_tokens"] for r in sweep], dtype=float))
    def sl(key):
        y = np.log10(np.array([r[key]["ttft_after_done_ms"] for r in sweep]) + 1e-6)
        return float(np.polyfit(x, y, 1)[0])
    res["slope_ttft_over_L"] = dict(b0=sl("b0"), c0_cache=sl("c0_cache"),
                                    c0_cache_stream=sl("c0_cache_stream"),
                                    c0_full=sl("c0_full"))
    res["block_budget_ok"] = bool(all(r["b0"]["block_max_ms"] <= BUDGET_MS for r in rows))
    res["b0_block_mean_ms"] = float(np.mean([r["b0"]["block_mean_ms"] for r in rows]))
    # 深度响应：d30 vs d200 的每块成本（B0 应不变，C0-cache 随深度涨）
    r30 = next(r for r in rows if r["tag"] == "r1_port_d30")
    r200 = next(r for r in rows if r["tag"] == "depth200")
    res["block_mean_by_depth"] = dict(
        b0=dict(d30=r30["b0"]["block_mean_ms"], d200=r200["b0"]["block_mean_ms"]),
        c0_cache=dict(d30=r30["c0_cache_stream"]["block_mean_ms"],
                      d200=r200["c0_cache_stream"]["block_mean_ms"]))
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("DONE ->", a.out, flush=True)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows",)}, indent=1,
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
