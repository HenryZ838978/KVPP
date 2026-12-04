"""Samantha / Joi-router P1 关口实验：oracle 注入。

问题：Base（短窗口、无 profile）要被"推"多少、推哪几层、推几维，才能复现 Instruct（完整前缀）的下一 token 分布？
如果低秩 + 少层的 oracle 都救不回来，任何 latent router 都救不回来。

记号（同一份 teacher 回复 token，四种上下文）：
  IF = Instruct + 完整前缀(profile system + 全历史)   ← 目标 C0
  IS = Instruct + 短窗口(无 profile，只留上一轮)        ← C3
  BF = Base + 完整前缀(纯文本格式)                      ← 只差"对齐"(A)
  BS = Base + 短窗口                                    ← 主实验起点(A+B)
  Δ_full = h_IF − h_BS（A+B），Δ_A = h_IF − h_BF（只 A）；取回复 token 对齐位置，每层 decoder 输出。

阶段：
  teacher : IF 贪心生成回复（≤96 token）
  collect : 四路前向，存 Δ、基线 KL
  analyze : 谱（有效秩、held-out 能量占比）、沿 token 自相关、从 base 残差线性可预测性
  inject  : 闭环 oracle 校正 h ← h + U_r U_rᵀ (h_IF − h)，扫 秩 × 层集合，测 KL/top1/CE（vs IF）

用法: python p1_oracle.py --fam qwen --base <path> --inst <path> --dialogs 'dialogs_*.jsonl' --out results/qwen --stage all
"""
import argparse, gc, glob, json, math, os, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"
MAXNEW = 96

# ---------------- 上下文构造 ----------------
def msgs_inst(d, full):
    turns = d["turns"] if full else d["turns"][-1:]
    m = [{"role": "system", "content": d["system"]}] if full else []
    for t in turns:
        m += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
    return m + [{"role": "user", "content": d["final_user"]}]

def text_base(d, full):
    s = HEADER
    if full:
        s += "【背景资料】\n" + d["system"] + "\n\n"
    for t in (d["turns"] if full else d["turns"][-1:]):
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s + f"用户：{d['final_user']}\nSamantha："

def prefix_ids(tok, d, kind):
    if kind in ("IF", "IS"):
        txt = tok.apply_chat_template(msgs_inst(d, kind == "IF"), add_generation_prompt=True, tokenize=False)
        return tok(txt, add_special_tokens=False).input_ids
    return tok(text_base(d, kind == "BF"), add_special_tokens=True).input_ids

# ---------------- hooks ----------------
class Hooks:
    """在每个 decoder layer 输出上：捕获对齐位置的残差 / 做闭环校正。"""
    def __init__(self, model):
        self.layers = model.model.layers
        self.sl = None; self.capture = False; self.store = {}
        self.inj = {}   # l -> dict(mode, tgt[n,d], U[d,r] or None, mu[d])
        self.hs = [ly.register_forward_hook(self._mk(i)) for i, ly in enumerate(self.layers)]

    def _mk(self, i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if i in self.inj:
                spec = self.inj[i]; h = h.clone(); x = h[0, self.sl].float()
                if spec["mode"] == "mean":
                    x = x + spec["mu"]
                elif spec["mode"] == "full":
                    x = spec["tgt"]
                else:  # 低秩闭环
                    U = spec["U"]; x = x + ((spec["tgt"] - x) @ U) @ U.T
                h[0, self.sl] = x.to(h.dtype)
            if self.capture:
                self.store[i] = h[0, self.sl].float()
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h
        return hook

def run(model, hooks, ids, p, n, capture=False, inj=None):
    hooks.sl = slice(p - 1, p - 1 + n); hooks.capture = capture; hooks.store = {}; hooks.inj = inj or {}
    x = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        logits = model(input_ids=x).logits[0, p - 1:p - 1 + n].float()
    hooks.inj = {}; hooks.capture = False
    return F.log_softmax(logits, -1), hooks.store

def kl_stats(lp_t, lp_s, tgt):
    V = min(lp_t.shape[-1], lp_s.shape[-1]); lp_t, lp_s = lp_t[:, :V], lp_s[:, :V]
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1)
    top1 = (lp_t.argmax(-1) == lp_s.argmax(-1)).float()
    ce = -lp_s.gather(-1, tgt[:, None])[:, 0]
    return kl.cpu(), top1.cpu(), ce.cpu()

# ---------------- stages ----------------
def load(path, gpu):
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": gpu}).eval()
    return tok, m

def stop_ids(tok):
    s = {tok.eos_token_id}
    for t in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|end_of_text|>"]:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id: s.add(i)
    return [i for i in s if i is not None]

def stage_teacher(a, D):
    tok, m = load(a.inst, a.gpu_i); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    stops = stop_ids(tok); out = []
    for b in range(0, len(D), 16):
        batch = D[b:b + 16]
        pre = [prefix_ids(tok, d, "IF") for d in batch]; L = max(map(len, pre))
        ids = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in pre], device=m.device)
        att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in pre], device=m.device)
        with torch.no_grad():
            g = m.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAXNEW, do_sample=False,
                           eos_token_id=stops, pad_token_id=tok.pad_token_id)
        for d, row in zip(batch, g[:, L:].tolist()):
            r = []
            for t in row:
                if t in stops or t == tok.pad_token_id: break
                r.append(t)
            out.append(dict(id=d["id"], resp=r, text=tok.decode(r)))
        print(f"[teacher] {b + len(batch)}/{len(D)}", flush=True)
    json.dump(out, open(f"{a.out}/teacher.json", "w"), ensure_ascii=False, indent=0)

def stage_collect(a, D):
    tok_i, mi = load(a.inst, a.gpu_i); tok_b, mb = load(a.base, a.gpu_b)
    probe = "你好，今天天气不错，我们聊聊吧。"
    assert tok_i(probe).input_ids[-5:] == tok_b(probe).input_ids[-5:], "tokenizer 不一致"
    hi, hb = Hooks(mi), Hooks(mb)
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.out}/teacher.json"))}
    L = len(hi.layers); keepL = sorted({L // 4, L // 2, 3 * L // 4})
    dF = [[] for _ in range(L)]; dA = [[] for _ in range(L)]; nIF = [[] for _ in range(L)]
    hBS = {l: [] for l in keepL}; hBF = {l: [] for l in keepL}; meta = []; base_kl = {k: [] for k in ["IS", "BF", "BS"]}
    t0 = time.time()
    for k, d in enumerate(D):
        r = T[d["id"]]
        if len(r) < 4: continue
        n = len(r); tgt = torch.tensor(r)
        P = {kind: prefix_ids(tok_i if kind[0] == "I" else tok_b, d, kind) for kind in ["IF", "IS", "BF", "BS"]}
        lpIF, sIF = run(mi, hi, P["IF"] + r, len(P["IF"]), n, capture=True)
        lpIS, _ = run(mi, hi, P["IS"] + r, len(P["IS"]), n)
        lpBF, sBF = run(mb, hb, P["BF"] + r, len(P["BF"]), n, capture=True)
        lpBS, sBS = run(mb, hb, P["BS"] + r, len(P["BS"]), n, capture=True)
        for kind, lp in [("IS", lpIS), ("BF", lpBF), ("BS", lpBS)]:
            base_kl[kind].append(torch.stack(kl_stats(lpIF, lp.to(lpIF.device), tgt.to(lpIF.device)), 1))
        for l in range(L):
            x = sIF[l].cpu()
            dF[l].append((x - sBS[l].cpu()).half()); dA[l].append((x - sBF[l].cpu()).half())
            nIF[l].append(x.norm(dim=-1))
        for l in keepL:
            hBS[l].append(sBS[l].cpu().half()); hBF[l].append(sBF[l].cpu().half())
        meta += [(d["id"], i, int(d["probe"]), int(d["id"] % 5 == 0)) for i in range(n)]
        if k % 20 == 0: print(f"[collect] {k}/{len(D)} {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(dF=torch.stack([torch.cat(x) for x in dF]), dA=torch.stack([torch.cat(x) for x in dA]),
                    nIF=torch.stack([torch.cat(x) for x in nIF]),
                    hBS={l: torch.cat(v) for l, v in hBS.items()}, hBF={l: torch.cat(v) for l, v in hBF.items()},
                    meta=torch.tensor(meta), base_kl={k: torch.cat(v) for k, v in base_kl.items()}),
               f"{a.out}/collect.pt")

def stage_analyze(a):
    C = torch.load(f"{a.out}/collect.pt"); meta = C["meta"]; test = meta[:, 3].bool(); train = ~test
    dev = f"cuda:{a.gpu_b}"; L = C["dF"].shape[0]; res = {"L": L, "ntok_train": int(train.sum()), "ntok_test": int(test.sum())}
    probe = meta[:, 2].bool()
    res["baseline_kl"] = {k: dict(kl=v[:, 0].mean().item(), top1=v[:, 1].mean().item(), ce=v[:, 2].mean().item(),
                                  kl_probe=v[probe, 0].mean().item(), kl_nonprobe=v[~probe, 0].mean().item())
                          for k, v in C["base_kl"].items()}
    bases = {}
    # 同一对话内相邻 token 对（用于自相关）
    did = meta[:, 0]; pos = meta[:, 1]
    for name in ["dF", "dA"]:
        per = []; bases[name] = {}
        for l in range(L):
            X = C[name][l].to(dev).float(); Xtr, Xte = X[train], X[test]
            mu = Xtr.mean(0)
            ev, U = torch.linalg.eigh((Xtr.T @ Xtr).double() / len(Xtr)); ev, U = ev.flip(0).clamp(min=0), U.flip(1).float()
            pr = (ev.sum() ** 2 / (ev ** 2).sum()).item()
            Ute = (Xte @ U); tot = (Xte ** 2).sum()
            energy = {r: ((Ute[:, :r] ** 2).sum() / tot).item() for r in [1, 4, 16, 64, 256]}
            Xc = Xte - mu; mean_share = 1 - (Xc ** 2).sum().item() / tot.item()
            rel = (Xte.norm(dim=-1) / C["nIF"][l][test].to(dev)).mean().item()
            ac = {}
            idx = torch.nonzero(test)[:, 0]
            for k in [1, 2, 4, 8, 16, 32]:
                i0 = idx[:-k]; i1 = idx[k:]
                ok = (did[i0] == did[i1]) & (pos[i1] - pos[i0] == k)
                if ok.sum() < 10: continue
                a0, a1 = (X[i0[ok]] - mu), (X[i1[ok]] - mu)
                ac[k] = F.cosine_similarity(a0, a1, dim=-1).mean().item()
            i0 = idx[:-1]; i1 = idx[1:]; ok = (did[i0] == did[i1])
            innov = ((X[i1[ok]] - X[i0[ok]]).norm(dim=-1) / X[i1[ok]].norm(dim=-1)).mean().item()
            per.append(dict(layer=l, PR=pr, energy_heldout=energy, mean_share=mean_share, rel_norm=rel,
                            autocorr_centered=ac, innovation=innov))
            bases[name][l] = dict(U=U[:, :256].half().cpu(), mu=mu.cpu())
            del X, Xtr, Xte, U, Ute
        res[name] = per
        print(f"[analyze] {name} done", flush=True)
    # 从 base 残差线性预测 Δ 的 top-64 系数（router 只看当前 token 时的下界）
    res["linpred"] = {}
    for name, hk in [("dF", "hBS"), ("dA", "hBF")]:
        for l, H in C[hk].items():
            U = bases[name][l]["U"][:, :64].float().to(dev)
            Y = C[name][l].to(dev).float() @ U; Xh = H.to(dev).float()
            Xh = torch.cat([Xh, torch.ones(len(Xh), 1, device=dev)], 1)
            Xtr, Ytr, Xte, Yte = Xh[train], Y[train], Xh[test], Y[test]
            best = None
            for lam in [1e1, 1e2, 1e3, 1e4]:
                W = torch.linalg.solve(Xtr.T @ Xtr + lam * torch.eye(Xtr.shape[1], device=dev), Xtr.T @ Ytr)
                r2 = 1 - ((Xte @ W - Yte) ** 2).sum() / ((Yte - Ytr.mean(0)) ** 2).sum()
                best = max(best or -1e9, r2.item())
            res["linpred"][f"{name}_L{l}"] = best
    json.dump(res, open(f"{a.out}/analyze.json", "w"), indent=1)
    torch.save(bases, f"{a.out}/bases.pt")

def stage_inject(a, D):
    tok_i, mi = load(a.inst, a.gpu_i); tok_b, mb = load(a.base, a.gpu_b)
    hi, hb = Hooks(mi), Hooks(mb); L = len(hb.layers); dev = mb.device
    B = torch.load(f"{a.out}/bases.pt")
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.out}/teacher.json"))}
    sets = {"mid": [L // 2], "three": sorted({L // 4, L // 2, 3 * L // 4}), "every4": list(range(1, L, 4)), "all": list(range(L))}
    ranks = [4, 16, 64, 256]
    conds = [("none", None, None)] + [(f"{s}/{r}", s, r) for s in sets for r in ["mean"] + ranks + ["full"]]
    acc = {sc: {c[0]: [] for c in conds} for sc in ["short", "full"]}
    Ud = {name: {l: (B[name][l]["U"].float().to(dev), B[name][l]["mu"].float().to(dev)) for l in range(L)} for name in B}
    testD = [d for d in D if d["id"] % 5 == 0 and len(T.get(d["id"], [])) >= 4]
    t0 = time.time()
    for k, d in enumerate(testD):
        r = T[d["id"]]; n = len(r); tgt = torch.tensor(r, device=dev)
        pIF = prefix_ids(tok_i, d, "IF")
        lpIF, sIF = run(mi, hi, pIF + r, len(pIF), n, capture=True)
        lpIF = lpIF.to(dev); sIF = {l: v.to(dev) for l, v in sIF.items()}
        for sc, kind, bn in [("short", "BS", "dF"), ("full", "BF", "dA")]:
            p = prefix_ids(tok_b, d, kind); ids = p + r
            for cname, s, rk in conds:
                inj = {}
                if s is not None:
                    prev_mu = 0
                    for l in sets[s]:
                        U, mu = Ud[bn][l]
                        # 静态 steering：μ_l 是累积差，多层注入时只加增量，避免重复叠加
                        if rk == "mean": inj[l] = dict(mode="mean", mu=mu - prev_mu); prev_mu = mu
                        elif rk == "full": inj[l] = dict(mode="full", tgt=sIF[l])
                        else: inj[l] = dict(mode="lr", tgt=sIF[l], U=U[:, :rk])
                lp, _ = run(mb, hb, ids, len(p), n, inj=inj)
                st = torch.stack(kl_stats(lpIF, lp, tgt), 1)
                acc[sc][cname].append(torch.cat([st, torch.full((n, 1), float(d["probe"]))], 1))
        print(f"[inject] {k + 1}/{len(testD)} {time.time() - t0:.0f}s", flush=True)
    res = {}
    for sc in acc:
        res[sc] = {}
        for c, v in acc[sc].items():
            v = torch.cat(v); pr = v[:, 3].bool()
            res[sc][c] = dict(kl=v[:, 0].mean().item(), top1=v[:, 1].mean().item(), ce=v[:, 2].mean().item(),
                              kl_probe=v[pr, 0].mean().item() if pr.any() else None,
                              kl_nonprobe=v[~pr, 0].mean().item())
    json.dump(res, open(f"{a.out}/inject.json", "w"), indent=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam"); ap.add_argument("--base"); ap.add_argument("--inst"); ap.add_argument("--dialogs")
    ap.add_argument("--out"); ap.add_argument("--stage", default="all"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu_i", type=int, default=0); ap.add_argument("--gpu_b", type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = sorted([json.loads(l) for f in sorted(glob.glob(a.dialogs)) for l in open(f)], key=lambda d: d["id"])
    if a.limit: D = D[:a.limit]
    st = a.stage.split(",") if a.stage != "all" else ["teacher", "collect", "analyze", "inject"]
    for name, fn in [("teacher", lambda: stage_teacher(a, D)), ("collect", lambda: stage_collect(a, D)),
                     ("analyze", lambda: stage_analyze(a)), ("inject", lambda: stage_inject(a, D))]:
        if name in st:
            fn(); gc.collect(); torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
