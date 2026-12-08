"""Samantha G1 训练：可学习局部映射 f_l，闭环真实注入，KL(IF‖student) 蒸馏。
数据：results/r_qwen25_v2/{teacher.json, g1collect.pt(tvals/tidx)}，对话 data/v2_short_*.jsonl。
模型：每注入层（range(1,L-2,4)，7 层）一个瓶颈 MLP：f_l(h) = W_dn σ(W_mid σ(W_up h))，瓶颈 256（秩 256 的可学习版）。
训练：base 冻结；前缀段 no_grad 算 KV cache，reply 段带 grad 前向；hook 里 h ← h + f_l(h)（逐 token 闭环）。
     loss = teacher top-64 KL + 尾桶项。切分按 PREREG §2（id%10==0 test / ==5 val / 其余 train）。
     注意：KV 路径下 reply 首 token 的预测（来自前缀末位 hidden）不依赖 f_l，训练 loss 里该项为常数，无碍。
eval：与 g1_data.stage_inject 完全同口径（整段全前向、sl 含前缀末位、含 token0），R = 1 − KL(student)/KL(none)。
用法: python train_g1.py --base $M/Qwen2.5-7B --data results/r_qwen25_v2 --out runs/g1_train \
        --epochs 3 --bs 4 --gpu 2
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
    txt = tok.apply_chat_template(msgs_inst(d, True), add_generation_prompt=True, tokenize=False,
                                  enable_thinking=False)   # Qwen3 no-thinking 口径（g1_data_q3.py 同）
    return tok(txt, add_special_tokens=False).input_ids

class Bottleneck(nn.Module):
    def __init__(self, dim, rank, hidden=1024):
        super().__init__()
        self.up = nn.Linear(dim, hidden); self.mid = nn.Linear(hidden, rank); self.dn = nn.Linear(rank, dim)
        nn.init.zeros_(self.dn.weight); nn.init.zeros_(self.dn.bias)  # 零初始化：起步=无注入
    def forward(self, h):
        return self.dn(F.gelu(self.mid(F.gelu(self.up(h)))))

class TrainHooks:
    """decoder layer 输出 hook：在注入层对 reply 段做闭环校正（带梯度）。"""
    def __init__(self, model, nets):
        self.layers = model.model.layers
        self.nets = nets          # {layer_idx: module}
        self.inj_layers = set(nets)
        self.sl = None            # 前缀前向期间必须为 None！
        self.hs = [ly.register_forward_hook(self._mk(i)) for i, ly in enumerate(self.layers)]
    def _mk(self, i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if i in self.inj_layers and self.sl is not None:
                h = h.clone()
                x = h[0, self.sl]
                h[0, self.sl] = (x + self.nets[i](x.float())).to(h.dtype)
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h
        return hook

def topk_kl(lp_s, tvals, tidx):
    """teacher top-64 KL + 尾桶项。lp_s [n,V]，tvals/tidx [n,64]。"""
    ls = lp_s.gather(-1, tidx)
    p = tvals.exp()
    main = (p * (tvals - ls)).sum(-1)
    p_tail = (1 - p.sum(-1)).clamp(min=1e-6)
    mask = torch.zeros_like(lp_s, dtype=torch.bool).scatter(-1, tidx, True)
    s_tail = torch.logsumexp(lp_s.masked_fill(mask, -3e38), -1).exp().clamp(min=1e-12)
    tail = p_tail * (torch.log(p_tail) - torch.log(s_tail))
    return (main + tail).mean()

def eval_full(mi, mb, hooks, tok_i, tok_b, T, D, dev, dev_i, enabled):
    """与 g1_data.stage_inject 同口径：全前向（无 KV cache）、sl 含前缀末位、全词表 KL(IF‖·) + top1。
    mi 在 dev_i、mb 在 dev；各自的输入张量建在各自设备上。"""
    kls, t1s = [], []
    with torch.no_grad():
        for d in D:
            r = T[d["id"]]; n = len(r)
            pI = prefix_ids_i(tok_i, d)
            lpIF = F.log_softmax(mi(input_ids=torch.tensor([pI + r], device=dev_i))
                                 .logits[0, len(pI) - 1:len(pI) - 1 + n].float(), -1)
            pfx = prefix_ids_bs(tok_b, d); p = len(pfx); ids = pfx + r
            hooks.sl = slice(p - 1, p - 1 + n) if enabled else None
            lp = F.log_softmax(mb(input_ids=torch.tensor([ids], device=dev))
                               .logits[0, p - 1:p - 1 + n].float(), -1)
            lpIF = lpIF.to(dev); lp = lp.to(dev)
            kls.append((lpIF.exp() * (lpIF - lp)).sum(-1).mean().item())
            t1s.append((lpIF.argmax(-1) == lp.argmax(-1)).float().mean().item())
    hooks.sl = None
    return sum(kls) / len(kls), sum(t1s) / len(t1s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--inst", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=256); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpu_i", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval_only", type=int, default=0)
    ap.add_argument("--final_test", default="")   # R10：final_test id 列表（train 剔除、te 替换）
    ap.add_argument("--resume", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": a.gpu}).eval()
    for p in base.parameters(): p.requires_grad_(False)
    L = len(base.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))  # PREREG R1：排除最后两层
    nets = nn.ModuleList([Bottleneck(base.config.hidden_size, a.rank) for _ in layers])
    lmap = {l: i for i, l in enumerate(layers)}
    nets.to(dev).float()
    opt = torch.optim.AdamW(nets.parameters(), lr=a.lr, weight_decay=0.01)

    D = sorted([json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)],
               key=lambda d: d["id"])
    if a.limit: D = D[:a.limit]
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.data}/teacher.json"))}
    C = torch.load(f"{a.data}/g1collect.pt", map_location="cpu")
    meta = C["meta"]; tvals, tidx = C["tvals"], C["tidx"]
    # meta 按 collect 顺序（D 序）逐对话连续 → 每条对话占行区间 [s,e)
    segs, ids_in_order, start = [], [], 0
    for row in meta.tolist():
        if not ids_in_order or ids_in_order[-1] != row[0]:
            ids_in_order.append(row[0]); segs.append([start, None])
        start += 1
    for i in range(1, len(segs)): segs[i - 1][1] = segs[i][0]
    segs[-1][1] = len(meta)
    seg_of = {ids_in_order[i]: segs[i] for i in range(len(ids_in_order))}

    ds = [d for d in D if d["id"] in seg_of]
    tr = [d for d in ds if d["id"] % 10 not in (0, 5)]
    va = [d for d in ds if d["id"] % 10 == 5]
    te = [d for d in ds if d["id"] % 10 == 0]
    if a.final_test:                                  # R9/R10：final_test 基线卫生（G1 未见过）
        ft = set(json.load(open(a.final_test))["ids"])
        tr = [d for d in tr if d["id"] not in ft]
        te = [d for d in ds if d["id"] in ft]
    print(f"train {len(tr)} val {len(va)} test {len(te)} layers {layers}", flush=True)

    hooks = TrainHooks(base, {l: nets[lmap[l]] for l in layers})

    def run_one(d):
        """训练路径：前缀 no_grad KV cache；reply 段带 grad，hook 注入其 hidden。"""
        r = T[d["id"]]; n = len(r)
        p = prefix_ids_bs(tok, d)
        hooks.sl = None  # 前缀前向不得注入
        with torch.no_grad():
            po = base(input_ids=torch.tensor([p], device=dev), use_cache=True)
        lp0 = F.log_softmax(po.logits[0, -1].float(), -1)  # token0 预测：常数项（不依赖 f_l）
        hooks.sl = slice(0, n)
        out = base(input_ids=torch.tensor([r], device=dev),
                   past_key_values=po.past_key_values, use_cache=False)
        lpr = F.log_softmax(out.logits[0].float(), -1)      # 行 i 预测 r_{i+1}
        lp = torch.cat([lp0[None], lpr[:-1]])               # [n,V] 对齐 tvals
        s, e = seg_of[d["id"]]
        return topk_kl(lp, tvals[s:e].to(dev), tidx[s:e].to(dev))

    step = 0; t0 = time.time(); best = float("inf")
    if a.resume:
        nets.load_state_dict(torch.load(a.resume, map_location="cpu"))
        print(f"loaded {a.resume}", flush=True)
    for ep in ([] if a.eval_only else range(a.epochs)):
        rng = torch.Generator().manual_seed(1000 + ep)
        order = torch.randperm(len(tr), generator=rng).tolist()
        for b0 in range(0, len(order), a.bs):
            batch = [tr[i] for i in order[b0:b0 + a.bs]]
            opt.zero_grad()
            tot = 0.0
            for d in batch:
                l = run_one(d) / len(batch)
                l.backward()  # 逐样本反传，及时释放激活
                tot += l.item()
            opt.step(); step += 1
            if step % 50 == 0:
                print(f"ep{ep} step{step} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
            if step % 300 == 0:
                nets.eval()
                with torch.no_grad():
                    vl = sum(run_one(d).item() for d in va[:40]) / min(40, len(va))
                nets.train()
                print(f"[val] step{step} KL {vl:.4f}", flush=True)
                if vl < best:
                    best = vl; torch.save(nets.state_dict(), f"{a.out}/nets_best.pt")
    torch.save(nets.state_dict(), f"{a.out}/nets.pt")

    # ---- test 评估（与 g1_data 同口径；none 与 student 各一遍）----
    tok_i = AutoTokenizer.from_pretrained(a.inst)
    mi = AutoModelForCausalLM.from_pretrained(a.inst, dtype=torch.bfloat16,
                                              device_map={"": a.gpu_i}).eval()
    nets.eval()
    dev_i = f"cuda:{a.gpu_i}"
    kl_none, t1_none = eval_full(mi, base, hooks, tok_i, tok, T, te, dev, dev_i, enabled=False)
    kl_stu, t1_stu = eval_full(mi, base, hooks, tok_i, tok, T, te, dev, dev_i, enabled=True)
    R = 1 - kl_stu / kl_none
    orc = json.load(open(f"{a.data}/oracle.json")) if os.path.exists(f"{a.data}/oracle.json") else {}
    R_orc = (1 - orc["oracle"]["kl"] / orc["none"]["kl"]) if orc.get("oracle") else None
    res = dict(kl_none=kl_none, kl_student=kl_stu, top1_none=t1_none, top1_student=t1_stu,
               R=R, R_oracle=R_orc,
               pass_g1=bool(R >= 0.5 * R_orc and t1_stu > t1_none) if R_orc is not None else None)
    json.dump(res, open(f"{a.out}/eval.json", "w"), indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
