"""Samantha G2 训练：G1 之上加循环状态（GRU），错配历史对照（PREREG §4）。
结构：delta_l = f_l(h) + g_l(s)，f_l = G1 的 Bottleneck（热启动，冻结或微调），
g_l(s): 512 → 1024 → 256 → dim 瓶颈（零初始化输出层 → 起步等价 G1）。
状态：s = GRU(pooled 被截上下文 hidden)（g2_state.py 预计算序列，输入 3584 → hidden 512）。
训练 loss 同 G1（teacher top-64 KL + 尾桶），状态用真历史。
eval（test，全词表 KL(IF‖·)，与 g1_data 同口径）四条件：
  none / G1（仅 f_l）/ G2-真 / G2-错配（状态喂 pairs[id] 的序列）。
判据（PREREG §4）：
  a) probe KL(G2真) ≤ 0.9 × probe KL(G2错配)；
  b) 错配不比 G1 好 >3%（KL(错配) ≥ 0.97×KL(G1)）；
  c) 长对话 40/60 轮的（KL错配−KL真）≥ 第 10 轮改善的一半；
  d) nonprobe KL(G2真) ≤ 1.05 × KL(G1)。
用法: python train_g2.py --base $M/Qwen2.5-7B --inst $M/Qwen2.5-7B-Instruct \
        --data results/r_qwen25_v2 --g1 runs/g1_train/nets_best.pt --out runs/g2_train \
        --epochs 2 --gpu 2 --gpu_i 6
"""
import argparse, glob, json, os, time
import torch, torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"

def msgs_inst(d, full):
    turns = d["turns"] if full else d["turns"][-1:]
    m = [{"role": "system", "content": d["system"]}] if full else []
    for t in turns:
        m += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
    return m + [{"role": "user", "content": d["final_user"]}]

def text_base(d):
    s = HEADER
    for t in d["turns"][-1:]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s + f"用户：{d['final_user']}\nSamantha："

def prefix_ids_bs(tok, d):
    return tok(text_base(d), add_special_tokens=True).input_ids

def prefix_ids_i(tok, d):
    txt = tok.apply_chat_template(msgs_inst(d, True), add_generation_prompt=True, tokenize=False)
    return tok(txt, add_special_tokens=False).input_ids

class Bottleneck(nn.Module):
    def __init__(self, dim, rank, hidden=1024, in_dim=None):
        super().__init__()
        in_dim = in_dim or dim
        self.up = nn.Linear(in_dim, hidden); self.mid = nn.Linear(hidden, rank)
        self.dn = nn.Linear(rank, dim)
        nn.init.zeros_(self.dn.weight); nn.init.zeros_(self.dn.bias)
    def forward(self, h):
        return self.dn(F.gelu(self.mid(F.gelu(self.up(h)))))

class TrainHooks:
    """同 train_g1：decoder 层输出 hook，注入 reply 段。nets: {layer: fn(h, s) -> delta}；
    运行时改 hooks.nets 即可切换条件（none=g1=空表）。"""
    def __init__(self, model, nets):
        self.layers = model.model.layers
        self.nets = dict(nets)
        self.sl = None; self.s = None
        self.hs = [ly.register_forward_hook(self._mk(i)) for i, ly in enumerate(self.layers)]
    def _mk(self, i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.sl is not None and i in self.nets:
                h = h.clone()
                x = h[0, self.sl]
                d = self.nets[i](x.float(), self.s)
                h[0, self.sl] = (x + d).to(h.dtype)
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h
        return hook

def topk_kl(lp_s, tvals, tidx):
    ls = lp_s.gather(-1, tidx)
    p = tvals.exp()
    main = (p * (tvals - ls)).sum(-1)
    p_tail = (1 - p.sum(-1)).clamp(min=1e-6)
    mask = torch.zeros_like(lp_s, dtype=torch.bool).scatter(-1, tidx, True)
    s_tail = torch.logsumexp(lp_s.masked_fill(mask, -3e38), -1).exp().clamp(min=1e-12)
    return (main + p_tail * (torch.log(p_tail) - torch.log(s_tail))).mean()

def eval_full(mi, mb, hooks, tok_i, tok_b, T, D, dev, dev_i, state_fn):
    """全词表 KL + top1；state_fn(d) -> s tensor 或 None。mi 在 dev_i、mb 在 dev。返回逐对话 rows。"""
    rows = []
    with torch.no_grad():
        for d in D:
            r = T[d["id"]]; n = len(r)
            pI = prefix_ids_i(tok_i, d)
            lpIF = F.log_softmax(mi(input_ids=torch.tensor([pI + r], device=dev_i))
                                 .logits[0, len(pI) - 1:len(pI) - 1 + n].float(), -1).to(dev)
            pfx = prefix_ids_bs(tok_b, d); p = len(pfx); ids = pfx + r
            hooks.sl = slice(p - 1, p - 1 + n)
            hooks.s = state_fn(d)
            lp = F.log_softmax(mb(input_ids=torch.tensor([ids], device=dev))
                               .logits[0, p - 1:p - 1 + n].float(), -1)
            kl = (lpIF.exp() * (lpIF - lp)).sum(-1)
            t1 = (lpIF.argmax(-1) == lp.argmax(-1)).float()
            rows.append(dict(id=d["id"], probe=bool(d["probe"]), turns=len(d["turns"]),
                             kl=kl.mean().item(), t1=t1.mean().item()))
            hooks.s = None; hooks.sl = None
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--inst", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--g1", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=256); ap.add_argument("--sdim", type=int, default=512)
    ap.add_argument("--freeze_g1", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--gpu_i", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval_only", type=int, default=0)
    ap.add_argument("--resume", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    tok_i = AutoTokenizer.from_pretrained(a.inst)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": a.gpu}).eval()
    for p in base.parameters(): p.requires_grad_(False)
    L = len(base.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    dim = base.config.hidden_size

    C = torch.load(f"{a.data}/g1collect.pt", map_location="cpu")
    meta = C["meta"]; tvals, tidx = C["tvals"], C["tidx"]
    S = torch.load(f"{a.data}/g2state.pt", map_location="cpu")
    state, pairs = S["state"], S["pairs"]

    # f_l（G1 热启动）+ g_l（状态分支，零初始化）+ GRU
    fnet = nn.ModuleList([Bottleneck(dim, a.rank) for _ in layers])
    gnet = nn.ModuleList([Bottleneck(dim, a.rank, in_dim=a.sdim) for _ in layers])
    fnet.load_state_dict(torch.load(a.g1, map_location="cpu"))
    if a.freeze_g1:
        for p in fnet.parameters(): p.requires_grad_(False)
    gru = nn.GRU(dim, a.sdim, batch_first=True)
    lmap = {l: i for i, l in enumerate(layers)}
    nets = {l: (lambda h, s, i=i: fnet[i](h) + (gnet[i](s) if s is not None else torch.zeros_like(h)))
            for i, l in enumerate(layers)}
    trainable = list(gnet.parameters()) + (list(gru.parameters()))
    if not a.freeze_g1: trainable += list(fnet.parameters())
    to_train = nn.ModuleList([gnet, gru]).to(dev)
    fnet.to(dev).float()
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)

    D = sorted([json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)],
               key=lambda d: d["id"])
    if a.limit: D = D[:a.limit]
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.data}/teacher.json"))}
    # meta 段（同 train_g1）
    segs, ids_in_order, start = [], [], 0
    for row in meta.tolist():
        if not ids_in_order or ids_in_order[-1] != row[0]:
            ids_in_order.append(row[0]); segs.append([start, None])
        start += 1
    for i in range(1, len(segs)): segs[i - 1][1] = segs[i][0]
    segs[-1][1] = len(meta)
    seg_of = {ids_in_order[i]: segs[i] for i in range(len(ids_in_order))}

    ds = [d for d in D if d["id"] in seg_of and d["id"] in state]
    tr = [d for d in ds if d["id"] % 10 not in (0, 5)]
    va = [d for d in ds if d["id"] % 10 == 5]
    te = [d for d in ds if d["id"] % 10 == 0]
    print(f"train {len(tr)} val {len(va)} test {len(te)}", flush=True)

    hooks = TrainHooks(base, nets)

    def get_state(d, mismatch=False, grad=False):
        sid = pairs.get(d["id"], d["id"]) if mismatch else d["id"]
        seq = state[sid].to(dev).float().unsqueeze(0)      # [1, T', dim]
        if grad:
            s = gru(seq)[1][-1]                            # [1, sdim]
        else:
            with torch.no_grad():
                s = gru(seq)[1][-1]
        return s[0]

    def run_one(d):
        r = T[d["id"]]; n = len(r)
        p = prefix_ids_bs(tok, d)
        hooks.sl = None; hooks.s = None
        with torch.no_grad():
            po = base(input_ids=torch.tensor([p], device=dev), use_cache=True)
        lp0 = F.log_softmax(po.logits[0, -1].float(), -1)
        hooks.sl = slice(0, n); hooks.s = get_state(d, grad=True)
        out = base(input_ids=torch.tensor([r], device=dev),
                   past_key_values=po.past_key_values, use_cache=False)
        lpr = F.log_softmax(out.logits[0].float(), -1)
        lp = torch.cat([lp0[None], lpr[:-1]])
        s, e = seg_of[d["id"]]
        return topk_kl(lp, tvals[s:e].to(dev), tidx[s:e].to(dev))

    step = 0; t0 = time.time(); best = float("inf")
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu")
        gnet.load_state_dict(ck["gnet"]); gru.load_state_dict(ck["gru"])
        print(f"loaded {a.resume}", flush=True)
    for ep in ([] if a.eval_only else range(a.epochs)):
        rng = torch.Generator().manual_seed(2000 + ep)
        order = torch.randperm(len(tr), generator=rng).tolist()
        for b0 in range(0, len(order), a.bs):
            batch = [tr[i] for i in order[b0:b0 + a.bs]]
            opt.zero_grad(); tot = 0.0
            for d in batch:
                l = run_one(d) / len(batch)
                l.backward(); tot += l.item()
            opt.step(); step += 1
            if step % 50 == 0:
                print(f"ep{ep} step{step} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
            if step % 300 == 0:
                to_train.eval()
                with torch.no_grad():
                    vl = sum(run_one(d).item() for d in va[:40]) / min(40, len(va))
                to_train.train()
                print(f"[val] step{step} KL {vl:.4f}", flush=True)
                if vl < best:
                    best = vl
                    torch.save(dict(gnet=gnet.state_dict(), gru=gru.state_dict()), f"{a.out}/nets_best.pt")
    torch.save(dict(gnet=gnet.state_dict(), gru=gru.state_dict()), f"{a.out}/nets.pt")

    # ---- test 评估：none / G1 / G2真 / G2错配 ----
    to_train.eval()
    mi = AutoModelForCausalLM.from_pretrained(a.inst, dtype=torch.bfloat16,
                                              device_map={"": a.gpu_i}).eval()
    dev_i = f"cuda:{a.gpu_i}"
    full_nets = hooks.nets                       # f_l + g_l（训练后）
    g1_nets = {l: (lambda h, s, i=i: fnet[i](h)) for i, l in enumerate(layers)}
    res, rows_all = {}, {}
    for cname in ["none", "g1", "g2_true", "g2_mismatch"]:
        if cname == "none":
            hooks.nets = {}
            sfn = lambda d: None
        elif cname == "g1":
            hooks.nets = g1_nets
            sfn = lambda d: None
        else:
            hooks.nets = full_nets
            sfn = lambda d, mm=(cname == "g2_mismatch"): get_state(d, mismatch=mm)
        r = eval_full(mi, base, hooks, tok_i, tok, T, te, dev, dev_i, sfn)
        res[cname] = dict(kl=sum(x["kl"] for x in r) / len(r),
                          kl_probe=sum(x["kl"] for x in r if x["probe"]) / max(1, sum(1 for x in r if x["probe"])),
                          kl_nonprobe=sum(x["kl"] for x in r if not x["probe"]) / max(1, sum(1 for x in r if not x["probe"])),
                          top1=sum(x["t1"] for x in r) / len(r))
        rows_all[cname] = r
        print(cname, res[cname], flush=True)
    # ---- 判据（PREREG §4）----
    kl_g1, kl_mm = res["g1"]["kl"], res["g2_mismatch"]["kl"]
    pr_true, pr_mm = res["g2_true"]["kl_probe"], res["g2_mismatch"]["kl_probe"]
    crit = dict(
        a_probe=bool(pr_true <= 0.9 * pr_mm),
        b_capacity=bool(kl_mm >= 0.97 * kl_g1),
        d_nonprobe=bool(res["g2_true"]["kl_nonprobe"] <= 1.05 * res["g1"]["kl_nonprobe"]),
    )
    # c) 轮位改善：长桶 = turns>=40（覆盖第 40/60 轮），短桶 = 9<=turns<=12（≈第 10 轮）
    def bucket(rows, lo, hi=None):
        xs = [x["kl"] for x in rows if x["turns"] >= lo and (hi is None or x["turns"] <= hi)]
        return sum(xs) / max(1, len(xs))
    g_long = bucket(rows_all["g2_mismatch"], 40) - bucket(rows_all["g2_true"], 40)
    g_short = (bucket(rows_all["g2_mismatch"], 9, 12) - bucket(rows_all["g2_true"], 9, 12))
    crit["c_longdepth"] = bool(g_long >= 0.5 * g_short)
    out = dict(conditions=res, gains=dict(long_turns_ge40=g_long, short_turns_9_12=g_short),
               criteria=crit, pass_g2=bool(crit["a_probe"] and crit["b_capacity"]))
    json.dump(out, open(f"{a.out}/eval.json", "w"), indent=1)
    json.dump([dict(cond=c, **x) for c in rows_all for x in rows_all[c]],
              open(f"{a.out}/eval_rows.json", "w"))
    print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
