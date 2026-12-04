"""Samantha P2 生成管线（PREREG §5 + R10 计划）：七对照在第 10/20/50 轮自由生成。

C0=Instruct+完整前缀（teacher 同款）；C1=Base+完整前缀+URIAL 式 5-shot（train 池
固定 seed 20261204 采样）；C2=Base+router+短窗（主实验）；C3=Instruct+短窗；
C4=Instruct+router（同 C2 注入但 Instruct 底座：S 由 mi 对完整历史前向取特征，
生成用短窗 inst 前缀 + TrainHooks(mi)）；C5=Base+静态 steering（P1 every4/256
bases.pt 的 U U^T mu，每轮同向量，注入位置同 C2）；C6=Base+router 虚拟 KV 槽
（S 同 C2；短窗 prefill 后追加 8 个虚拟 token 扩展 KV cache，把 p-1 位置的
delta 经 o_proj 伪逆解成 8 槽的 V 覆写进 value_cache，生成步零注入——
等参数量投递方式对照）。

生成点：final_test 对话 d、截断 k∈{10,20,50}（len(turns)>=k+1）：
  历史 = system + turns[:k]，当前问 = turns[k]["user"]（真实下一轮，与前文衔接）。
C2 的状态 S：base 前向「HEADER+【背景资料】+turns[:k]」（不含当前问）取层 L/2、3L/4
拼接特征 → DeltaWrite → S（与 g2_state2.py 同特征口径，逐生成点现算）。
注入：TrainHooks 同款（f_l(h) + W_o·r）；前缀末位注入（与 eval_full 的 p-1 口径一致）；
生成步 sl=slice(0,1)（单 token 前向，x = h[0, 0:1] 即当前 token）。
解码：greedy，max_new 96，双换行或 EOS 停（口语短回复，PREREG R10）。
用法: python p2_gen.py --fam qwen25 --cond C2 --points 10,20,50 --out runs/p2_qwen25_C2.jsonl
"""
import argparse, glob, json, os, sys, time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_g2v2 import (Bottleneck, DeltaWrite, ReadProj, TrainHooks,
                        msgs_inst, text_base, prefix_ids_bs, prefix_ids_i)

M = "/cache/zhangjing/models"
FAM = {   # base / inst / G2 权重（全干净链）/ 干净 G1 权重（f_l）/ P1 bases（C5）
    "qwen25":  dict(base=f"{M}/Qwen2.5-7B",        inst=f"{M}/Qwen2.5-7B-Instruct",
                    g2="runs/g2v3_qwen25_ftest_clean", g1="runs/g1_train_ft",
                    bases="results/qwen/bases.pt"),
    "llama31": dict(base=f"{M}/Llama-3.1-8B",      inst=f"{M}/Llama-3.1-8B-Instruct",
                    g2="runs/ft_llama31",          g1="runs/g1_train_llama31_ft",
                    bases="results/llama/bases.pt"),
    "yi15":    dict(base=f"{M}/Yi-1.5-6B",        inst=f"{M}/Yi-1.5-6B-Chat",
                    g2="runs/ft_yi15",             g1="runs/g1_train_yi15_ft",
                    bases="results/yi/bases.pt"),
    "q3":      dict(base=f"{M}/Qwen3-8B-Base",     inst=f"{M}/Qwen3-8B",
                    g2="runs/ft_q3",               g1="runs/g1_train_q3_ft",
                    bases="results/r_qwen3/bases.pt"),
}
HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"

def text_trunc_k(d, k):
    """被截上下文（g2_state2.text_trunc 同口径，通用化到前 k 轮）。"""
    s = HEADER + "【背景资料】\n" + d["system"] + "\n\n"
    for t in d["turns"][:k]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s

def text_c1(d, k, shots, q):
    """C1：base 完整前缀 + URIAL 式 5-shot（shots 来自 train 池，固定 seed 20261204）。"""
    s = HEADER + "【背景资料】\n" + d["system"] + "\n\n"
    for t in d["turns"][:k]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    s += "\n# 示例（Samantha 的回答风格）\n"
    for u, a_ in shots:
        s += f"用户：{u}\nSamantha：{a_}\n"
    return s + f"\n用户：{q}\nSamantha："

def make_stop(tok):
    """统一停止判定（R11 第 4 条：C0/C2 停止条件必须对等）。v3：文本级检测。
    三个信号：EOS；双换行；"\n用户"（回合制格式里 assistant 回复结束的天然信号）。
    为什么必须文本级：Qwen 的 BPE 会把 "\n\n" 粘进前一个 token（"！\n\n"=87256、
    "」\n\n"=28581 都是单 token），孤立 271（"\n\n"）只是其中一种形态——
    v1（查 198,198）与 v2（加孤立 271）实测均 196/196 与旧代码 md5 一致、
    修复无效，教训是 id 级检测对 BPE 复合 token 结构性失效。"""
    su = "\n用户"
    eos = tok.eos_token_id
    def stop(nxt, gen):
        if nxt == eos: return "eos"
        tail = tok.decode(gen[-8:] + [nxt], skip_special_tokens=False)
        if "\n\n" in tail: return "nl2"
        if su in tail: return "user"
        return None
    return stop

def greedy_inst(mi, ids, tok_i, max_new, dev, stop=None):
    """inst 模型（C0/C3，无 hook）greedy 生成。stop 用 make_stop(tok_i)（对等）。"""
    if stop is None: stop = make_stop(tok_i)
    with torch.no_grad():
        po = mi(input_ids=torch.tensor([ids], device=dev), use_cache=True)
        gen = [int(po.logits[0, -1].argmax())]
        for _ in range(max_new - 1):
            out = mi(input_ids=torch.tensor([[gen[-1]]], device=dev),
                     past_key_values=po.past_key_values, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
            if stop(nxt, gen): break
            gen.append(nxt)
    return gen

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", required=True, choices=list(FAM))
    ap.add_argument("--cond", required=True, choices=["C0", "C1", "C2", "C3", "C4", "C5", "C6"])
    ap.add_argument("--points", default="10,20,50")
    ap.add_argument("--mode", choices=["turns", "probe"], default="turns")
    # probe 模式（GOAL §3「另设 profile 事实探针」）：final_test 中 probe=true 的对话，
    # 历史=system+全部 turns，当前问=final_user（考 profile 实体的探针问句）
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)      # smoke 用
    ap.add_argument("--heads", type=int, default=8); ap.add_argument("--dk", type=int, default=128)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--gpu_i", type=int, default=1)
    a = ap.parse_args()
    dev, dev_i = f"cuda:{a.gpu}", f"cuda:{a.gpu_i}"
    f = FAM[a.fam]

    tok = AutoTokenizer.from_pretrained(f["base"])
    base = mi = None
    if a.cond in ("C0", "C3", "C4"):   # Instruct 条件：只加载 mi（C0/C3 不用 base，双模型同卡会 OOM）
        tok_i = AutoTokenizer.from_pretrained(f["inst"])
        mi = AutoModelForCausalLM.from_pretrained(f["inst"], dtype=torch.bfloat16,
                                                   device_map={"": a.gpu_i}).eval()
        m = mi
    else:
        base = AutoModelForCausalLM.from_pretrained(f["base"], dtype=torch.bfloat16,
                                                    device_map={"": a.gpu}).eval()
        m = base
    L = len(m.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    dim = m.config.hidden_size
    hist_layers = [L // 2, 3 * L // 4]
    hist_dim = 2 * dim

    if a.cond in ("C2", "C4", "C6"):                     # router 组件（dw/rp/fnet）
        devr = dev_i if a.cond == "C4" else dev
        ck = torch.load(f"{f['g2']}/nets.pt", map_location="cpu")
        dw = DeltaWrite(hist_dim, a.heads, a.dk, a.dk, decay="none")
        dw.load_state_dict(ck["dw"]); dw.to(devr).float().eval()
        rp = nn.ModuleList([ReadProj(dim, a.heads, a.dk, a.dk) for _ in layers])
        rp.load_state_dict(ck["rp"]); rp.to(devr).float().eval()
        fnet = nn.ModuleList([Bottleneck(dim, a.rank) for _ in layers])
        fnet.load_state_dict(torch.load(f"{f['g1']}/nets_best.pt", map_location="cpu"))
        fnet.to(devr).float().eval()
        nets = {l: (lambda h, S, i=i: fnet[i](h) + rp[i](h, S)) for i, l in enumerate(layers)}
        if a.cond == "C4":
            hooks = TrainHooks(mi, nets)                  # 注入挂在 mi 上
        elif a.cond == "C2":
            hooks = TrainHooks(base, nets)
        if a.cond in ("C2", "C6"):
            buf = {ly: [] for ly in hist_layers}         # 截断历史特征捕获
            for ly in hist_layers:
                base.model.layers[ly].register_forward_hook(
                    (lambda b: lambda mod, inp, out: b.append(out[0] if isinstance(out, tuple) else out))(buf[ly]))
        if a.cond == "C4":                               # mi 的历史特征捕获（S 的输入）
            buf = {ly: [] for ly in hist_layers}
            for ly in hist_layers:
                mi.model.layers[ly].register_forward_hook(
                    (lambda b: lambda mod, inp, out: b.append(out[0] if isinstance(out, tuple) else out))(buf[ly]))
    elif a.cond == "C5":                                 # 静态 steering：P1 bases 常量 delta
        dF = torch.load(f["bases"], map_location="cpu")["dF"]
        sd = {}
        for l in layers:
            U, mu = dF[l]["U"].float(), dF[l]["mu"].float()
            sd[l] = (U @ (U.T @ mu)).to(dev)               # U U^T mu（P1 every4/256 口径）
        nets = {l: (lambda h, S, d=sd[l]: d) for l in layers}
        hooks = TrainHooks(base, nets)
    if a.cond == "C6":                                   # 虚拟 KV 槽：捕获注入层 p-1 hidden + o_proj 聚合矩阵
        cap = {l: [] for l in layers}
        for l in layers:
            base.model.layers[l].register_forward_hook(
                (lambda b: lambda mod, inp, out: b.append((out[0] if isinstance(out, tuple) else out)[:, -1]))(cap[l]))
        cfg = base.config
        nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        hd = getattr(cfg, "head_dim", None) or dim // nh
        qpk = nh // nkv
        A = {}
        for l in layers:
            W = base.model.layers[l].self_attn.o_proj.weight.float()   # [dim, nh*hd]
            Am = torch.zeros(dim, nkv * hd, device=dev)
            for g_ in range(nkv):                        # GQA 组 g 的 V 经 o_proj 的聚合列块
                for h_ in range(g_ * qpk, (g_ + 1) * qpk):
                    Am[:, g_ * hd:(g_ + 1) * hd] += W[:, h_ * hd:(h_ + 1) * hd]
            A[l] = Am

    ft = set(json.load(open("results/r_qwen25_v2/final_test_ids.json"))["ids"])
    D = [json.loads(l) for f_ in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f_)]
    D = [d for d in D if d["id"] in ft]
    if a.mode == "probe":
        pts = [(d, len(d["turns"])) for d in D if d.get("probe")]
    else:
        ks = [int(x) for x in a.points.split(",")]
        pts = [(d, k) for d in D for k in ks if len(d["turns"]) >= k + 1]
    if a.limit: pts = pts[:a.limit]
    print(f"{a.fam} {a.cond}: {len(pts)} 生成点（{len(set(d['id'] for d, _ in pts))} 对话）", flush=True)

    out_f = open(a.out, "a")
    stop = make_stop(tok_i if a.cond == "C4" else tok)   # C4 由 mi 解码，EOS 用 inst 词表

    shots = None
    if a.cond == "C1":                                    # URIAL 5-shot（train 池，固定 seed）
        import random
        rng = random.Random(20261204)
        D0 = [json.loads(l) for f_ in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f_)]
        pool = [d0 for d0 in D0 if d0["id"] not in ft and d0["turns"]]
        shots = []
        for d0 in rng.sample(pool, 5):
            t = d0["turns"][rng.randrange(len(d0["turns"]))]
            shots.append((t["user"], t["assistant"]))
    t0 = time.time()
    for n, (d, k) in enumerate(pts):
        q = d["final_user"] if a.mode == "probe" else d["turns"][k]["user"]
        g = dict(id=d["id"], system=d["system"], turns=d["turns"][:k],
                 final_user=q)                              # 生成点视图
        if a.cond == "C0":                                # Instruct + 完整前缀（teacher 同款）
            ids = greedy_inst(mi, prefix_ids_i(tok_i, g), tok_i, a.max_new, dev_i)
            txt = tok_i.decode(ids, skip_special_tokens=True)
        elif a.cond == "C1":                              # Base + 完整前缀 + URIAL 式 5-shot
            ids = tok(text_c1(d, k, shots, q), add_special_tokens=True).input_ids
            gen = greedy_inst(base, ids, tok, a.max_new, dev, stop)
            txt = tok.decode(gen, skip_special_tokens=True)
        elif a.cond == "C3":                              # Instruct + 短窗（最后 1 轮）
            g3 = dict(g, turns=g["turns"][-1:])
            ids = greedy_inst(mi, prefix_ids_i(tok_i, g3), tok_i, a.max_new, dev_i)
            txt = tok_i.decode(ids, skip_special_tokens=True)
        elif a.cond == "C4":                              # Instruct + router（S 来自 mi 完整历史）
            with torch.no_grad():
                hist_msgs = [{"role": "system", "content": d["system"]}] + [
                    x for t in d["turns"][:k] for x in
                    ({"role": "user", "content": t["user"]},
                     {"role": "assistant", "content": t["assistant"]})]
                txt_h = tok_i.apply_chat_template(hist_msgs, add_generation_prompt=False,
                                                  tokenize=False, enable_thinking=False)
                for b in buf.values(): b.clear()
                mi(input_ids=torch.tensor([tok_i(txt_h, add_special_tokens=False).input_ids],
                                           device=dev_i))
                h = torch.cat([b[0][0] for b in buf.values()], -1)
                S = dw(h.float())
                g3 = dict(g, turns=g["turns"][-1:])
                pfx = prefix_ids_i(tok_i, g3); p = len(pfx)
                hooks.S = S
                hooks.sl = slice(p - 1, p)                # 前缀末位注入（同 C2 口径）
                po = mi(input_ids=torch.tensor([pfx], device=dev_i), use_cache=True)
                gen = [int(po.logits[0, -1].argmax())]
                hooks.sl = slice(0, 1)                    # 生成步：单 token 前向
                for _ in range(a.max_new - 1):
                    out = mi(input_ids=torch.tensor([[gen[-1]]], device=dev_i),
                             past_key_values=po.past_key_values, use_cache=True)
                    nxt = int(out.logits[0, -1].argmax())
                    if stop(nxt, gen): break
                    gen.append(nxt)
                hooks.sl = None; hooks.S = None
            txt = tok_i.decode(gen, skip_special_tokens=True)
        elif a.cond == "C6":                              # Base + router 虚拟 KV 槽（生成步零注入）
            with torch.no_grad():
                for b in buf.values(): b.clear()
                base(input_ids=torch.tensor([tok(text_trunc_k(d, k), add_special_tokens=True).input_ids],
                                             device=dev))
                h = torch.cat([b[0][0] for b in buf.values()], -1)   # [T, hist_dim]
                S = dw(h.float())
                pfx = prefix_ids_bs(tok, g); p = len(pfx)
                for c_ in cap.values(): c_.clear()
                po = base(input_ids=torch.tensor([pfx], device=dev), use_cache=True)
                gen = [int(po.logits[0, -1].argmax())]
                hl = {l: cap[l][0] for l in layers}       # 短窗 p-1 位置各注入层 hidden
                base(input_ids=torch.tensor([[pfx[-1]] * 8], device=dev),   # 8 虚拟 token 扩展 KV
                     past_key_values=po.past_key_values, use_cache=True)
                sc = (p + 8) / 8.0                         # 均匀注意力假设下的总权重补偿
                for i, l in enumerate(layers):
                    x = hl[l].float()                    # [1, dim]（cap 存的是 [:, -1]）
                    tgt = (fnet[i](x) + rp[i](x, S))[0] * sc
                    V = torch.linalg.lstsq(A[l], tgt).solution          # [nkv*hd]
                    po.past_key_values.layers[l].values[0, :, -8:, :] = \
                        V.view(nkv, 1, hd).to(dev).to(torch.bfloat16)   # 广播到 8 槽（transformers 5.5 Cache API）
                for _ in range(a.max_new - 1):
                    out = base(input_ids=torch.tensor([[gen[-1]]], device=dev),
                               past_key_values=po.past_key_values, use_cache=True)
                    nxt = int(out.logits[0, -1].argmax())
                    if stop(nxt, gen): break
                    gen.append(nxt)
            txt = tok.decode(gen, skip_special_tokens=True)
        elif a.cond == "C5":                              # Base + 静态 steering（每轮同向量，无 S）
            with torch.no_grad():
                pfx = prefix_ids_bs(tok, g); p = len(pfx)
                hooks.sl = slice(p - 1, p)                # 前缀末位注入（同 C2 口径）
                po = base(input_ids=torch.tensor([pfx], device=dev), use_cache=True)
                gen = [int(po.logits[0, -1].argmax())]
                hooks.sl = slice(0, 1)                    # 生成步：单 token 前向
                for _ in range(a.max_new - 1):
                    out = base(input_ids=torch.tensor([[gen[-1]]], device=dev),
                               past_key_values=po.past_key_values, use_cache=True)
                    nxt = int(out.logits[0, -1].argmax())
                    if stop(nxt, gen): break
                    gen.append(nxt)
                hooks.sl = None
            txt = tok.decode(gen, skip_special_tokens=True)
        else:                                             # C2：base + router + 短窗（主实验）
            with torch.no_grad():
                for b in buf.values(): b.clear()
                base(input_ids=torch.tensor([tok(text_trunc_k(d, k), add_special_tokens=True).input_ids],
                                             device=dev))
                h = torch.cat([b[0][0] for b in buf.values()], -1)   # [T, hist_dim]
                S = dw(h.float())
                pfx = prefix_ids_bs(tok, g); p = len(pfx)
                hooks.S = S
                hooks.sl = slice(p - 1, p)                # 前缀末位注入（eval_full 口径）
                po = base(input_ids=torch.tensor([pfx], device=dev), use_cache=True)
                gen = [int(po.logits[0, -1].argmax())]
                hooks.sl = slice(0, 1)                    # 生成步：单 token 前向
                for _ in range(a.max_new - 1):
                    out = base(input_ids=torch.tensor([[gen[-1]]], device=dev),
                               past_key_values=po.past_key_values, use_cache=True)
                    nxt = int(out.logits[0, -1].argmax())
                    if stop(nxt, gen): break
                    gen.append(nxt)
                hooks.sl = None; hooks.S = None
            txt = tok.decode(gen, skip_special_tokens=True)
        out_f.write(json.dumps(dict(id=d["id"], k=k, cond=a.cond, fam=a.fam, mode=a.mode, text=txt),
                               ensure_ascii=False) + "\n")
        out_f.flush()
        if (n + 1) % 20 == 0:
            print(f"{n+1}/{len(pts)} {(time.time()-t0)/60:.1f}min", flush=True)
    out_f.close()
    print(f"DONE {len(pts)} -> {a.out}", flush=True)

if __name__ == "__main__":
    main()
