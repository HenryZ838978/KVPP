"""Samantha G1 数据准备 + oracle 分母（Qwen3 对，no-thinking，v2 全量）。
基于 ../scripts/p1_oracle.py 修改，差异（PREREG §3 + R1）：
  1) train/val/test 切分按 v2 规则：id%10==0 test，id%10==5 val，其余 train；拟合只用 train；
  2) 注入层 = range(1, L-2, 4)（排除最后两层）；
  3) collect 额外存：7 个注入层的 hBS（fp16）+ teacher IF 的 top-64 logprobs/indices（G1 训练目标）；
  4) inject 只跑 none + every4/256（oracle 分母）。
用法: python g1_data.py --base $M/Qwen2.5-7B --inst $M/Qwen2.5-7B-Instruct \
        --dialogs 'data/v2_short_*.jsonl' --out results/r_qwen25_v2 --stage all
"""
import argparse, gc, glob, json, os, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"
MAXNEW = 96
TOPK = 64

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
        txt = tok.apply_chat_template(msgs_inst(d, kind == "IF"), add_generation_prompt=True,
                                      tokenize=False, enable_thinking=False)
        return tok(txt, add_special_tokens=False).input_ids
    return tok(text_base(d, kind == "BF"), add_special_tokens=True).input_ids

def split_of(did):
    return 0 if did % 10 == 0 else (1 if did % 10 == 5 else 2)  # 0=test 1=val 2=train

class Hooks:
    def __init__(self, model):
        self.layers = model.model.layers
        self.sl = None; self.capture = False; self.store = {}
        self.inj = {}
        self.hs = [ly.register_forward_hook(self._mk(i)) for i, ly in enumerate(self.layers)]

    def _mk(self, i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if i in self.inj:
                spec = self.inj[i]; h = h.clone(); x = h[0, self.sl].float()
                if spec["mode"] == "full":
                    x = spec["tgt"]
                else:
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
    return kl.cpu(), top1.cpu()

def load(path, gpu):
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": gpu}).eval()
    return tok, m

def stop_ids(tok):
    s = {tok.eos_token_id}
    for t in ["<|im_end|>", "<|eot_id|>", "</think", "<|end_of_text|>"]:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id: s.add(i)
    return [i for i in s if i is not None]

def stage_teacher(a, D):
    tok, m = load(a.inst, a.gpu_i); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    stops = stop_ids(tok)
    # 增量合并：跳过 teacher.json 里已有的 id
    done = {}
    if os.path.exists(f"{a.out}/teacher.json"):
        done = {t["id"]: t for t in json.load(open(f"{a.out}/teacher.json"))}
        print(f"[teacher] reuse {len(done)} existing", flush=True)
    D = [d for d in D if d["id"] not in done]
    print(f"[teacher] todo {len(D)}", flush=True)
    out = []
    for b in range(0, len(D), 16):
        chunk = D[b:b + 16]
        pre = [prefix_ids(tok, d, "IF") for d in chunk]; L = max(map(len, pre))
        B = max(1, min(16, 16000 // max(L, 1)))  # 长前缀自适应批（~16k token 预算）
        for c in range(0, len(chunk), B):
            batch = chunk[c:c + B]; pre_b = pre[c:c + B]; Lb = max(map(len, pre_b))
            ids = torch.tensor([[tok.pad_token_id] * (Lb - len(x)) + x for x in pre_b], device=m.device)
            att = torch.tensor([[0] * (Lb - len(x)) + [1] * len(x) for x in pre_b], device=m.device)
            with torch.no_grad():
                g = m.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAXNEW, do_sample=False,
                               eos_token_id=stops, pad_token_id=tok.pad_token_id)
            for d, row in zip(batch, g[:, Lb:].tolist()):
                r = []
                for t in row:
                    if t in stops or t == tok.pad_token_id: break
                    r.append(t)
                text = tok.decode(r)
                if "<think" in text:  # q3 no-thinking 校验：截断
                    r = r[:len(tok(text.split("<think")[0], add_special_tokens=False).input_ids)]
                out.append(dict(id=d["id"], resp=r, text=tok.decode(r)))
        print(f"[teacher] {b + len(chunk)}/{len(D)}", flush=True)
    json.dump(list(done.values()) + out, open(f"{a.out}/teacher.json", "w"), ensure_ascii=False, indent=0)

def stage_collect(a, D):
    tok_i, mi = load(a.inst, a.gpu_i); tok_b, mb = load(a.base, a.gpu_b)
    hi, hb = Hooks(mi), Hooks(mb)
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.out}/teacher.json"))}
    L = len(hb.layers); keepL = sorted(set(range(1, L - 2, 4)))  # 注入层（PREREG R1）
    # 增量合并：g1collect.pt 已有的 id 跳过，只算新对话，最后拼接
    old = None
    if os.path.exists(f"{a.out}/g1collect.pt"):
        old = torch.load(f"{a.out}/g1collect.pt", map_location="cpu")
        have = set(old["meta"][:, 0].tolist())
        print(f"[collect] reuse {len(have)} ids", flush=True)
    else:
        have = set()
    D = [d for d in D if d["id"] not in have]
    print(f"[collect] todo {len(D)}", flush=True)
    hBS = {l: [] for l in keepL}; tvals = []; tidx = []; meta = []; base_kl = {k: [] for k in ["IS", "BF", "BS"]}
    t0 = time.time()
    for k, d in enumerate(D):
        r = T.get(d["id"])
        if not r or len(r) < 4: continue
        n = len(r); tgt = torch.tensor(r)
        P = {kind: prefix_ids(tok_i if kind[0] == "I" else tok_b, d, kind) for kind in ["IF", "IS", "BF", "BS"]}
        lpIF, sIF = run(mi, hi, P["IF"] + r, len(P["IF"]), n, capture=True)
        lpIS, _ = run(mi, hi, P["IS"] + r, len(P["IS"]), n)
        lpBF, _ = run(mb, hb, P["BF"] + r, len(P["BF"]), n)
        lpBS, sBS = run(mb, hb, P["BS"] + r, len(P["BS"]), n, capture=True)
        for kind, lp in [("IS", lpIS), ("BF", lpBF), ("BS", lpBS)]:
            base_kl[kind].append(torch.stack(kl_stats(lpIF, lp.to(lpIF.device), tgt.to(lpIF.device)), 1))
        tv, ti_ = lpIF.topk(TOPK, dim=-1)
        tvals.append(tv.half().cpu()); tidx.append(ti_.int().cpu())
        for l in keepL:
            hBS[l].append(sBS[l].cpu().half())
        meta += [(d["id"], i, int(d["probe"]), split_of(d["id"])) for i in range(n)]
        if k % 100 == 0: print(f"[collect] {k}/{len(D)} {time.time() - t0:.0f}s", flush=True)
    if tvals:
        new = dict(hBS={l: torch.cat(v) for l, v in hBS.items()},
                   tvals=torch.cat(tvals), tidx=torch.cat(tidx),
                   meta=torch.tensor(meta), base_kl={k: torch.cat(v) for k, v in base_kl.items()})
        if old is not None:
            for l in new["hBS"]:
                assert l in old["hBS"], f"注入层不一致: {l}"
            old["hBS"].update({l: torch.cat([old["hBS"][l], new["hBS"][l]]) for l in new["hBS"]})
            for k in ["tvals", "tidx", "meta"]:
                old[k] = torch.cat([old[k], new[k]])
            old["base_kl"] = {k: torch.cat([old["base_kl"][k], new["base_kl"][k]]) for k in old["base_kl"]}
            new = old
        torch.save(new, f"{a.out}/g1collect.pt")
    else:
        print("[collect] nothing new to collect", flush=True)

def stage_analyze(a):
    C = torch.load(f"{a.out}/g1collect.pt"); meta = C["meta"]
    test = meta[:, 3] == 0; train = meta[:, 3] == 2  # 只用 train 拟合
    dev = f"cuda:{a.gpu_b}"
    # Δ 谱：复用 P1 结论无需重算；这里只算 oracle bases 需要的 dF 子空间。
    # dF = hIF − hBS 逐 token：collect 没存 hIF（体积大），oracle 注入在 inject 阶段重捕 hIF。
    # 但 bases 需要 dF 的协方差 → 用 (tvals 目标) 近似不可行，改为：重跑一遍前向只存 dF 的 Gram 统计。
    # 简化：直接在 inject 阶段用随机初始化?不行。→ 这里用「hBS 的补空间」近似不可行。
    # 结论：oracle bases 需要 dF；在此阶段重新前向一次 train 子样本（≤600 条）拿 dF 做 eigh。
    json.dump(dict(note="bases computed inside stage_inject via subsample"), open(f"{a.out}/analyze.json", "w"))

def stage_inject(a, D):
    # oracle 分母：every4/256（层 range(1,L-2,4)），dF 子空间用 train 子样本估计
    tok_i, mi = load(a.inst, a.gpu_i); tok_b, mb = load(a.base, a.gpu_b)
    hi, hb = Hooks(mi), Hooks(mb); L = len(hb.layers); dev = mb.device
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.out}/teacher.json"))}
    layers = sorted(set(range(1, L - 2, 4)))
    keepL = layers
    # ---- 先收集 train 子样本的 dF，拟合每层 U（秩256）----
    trD = [d for d in D if split_of(d["id"]) == 2 and len(T.get(d["id"], [])) >= 4]
    trD = trD[::max(1, len(trD) // 600)]  # 分层抽样（短/长混采，避免 id 排序偏斜）
    dF = {l: [] for l in layers}
    for d in trD:
        r = T[d["id"]]; n = len(r)
        pIF = prefix_ids(tok_i, d, "IF"); _, sIF = run(mi, hi, pIF + r, len(pIF), n, capture=True)
        pBS = prefix_ids(tok_b, d, "BS"); _, sBS = run(mb, hb, pBS + r, len(pBS), n, capture=True)
        for l in layers:
            dF[l].append((sIF[l].cpu() - sBS[l].cpu()).half())
    bases = {}
    for l in layers:
        X = torch.cat(dF[l]).to(dev).float()
        ev, U = torch.linalg.eigh((X.T @ X).double() / len(X)); U = U.flip(1).float()
        bases[l] = dict(U=U[:, :256].half().cpu()); del X
    print("[inject] bases done", flush=True)
    # ---- test 上跑 none + every4/256 ----
    Ud = {l: (bases[l]["U"].float().to(dev)) for l in layers}
    testD = [d for d in D if split_of(d["id"]) == 0 and len(T.get(d["id"], [])) >= 4]
    acc = {c: [] for c in ["none", "oracle"]}
    t0 = time.time()
    for k, d in enumerate(testD):
        r = T[d["id"]]; n = len(r); tgt = torch.tensor(r, device=dev)
        pIF = prefix_ids(tok_i, d, "IF")
        lpIF, sIF = run(mi, hi, pIF + r, len(pIF), n, capture=True)
        lpIF = lpIF.to(dev); sIF = {l: v.to(dev) for l, v in sIF.items()}
        p = prefix_ids(tok_b, d, "BS"); ids = p + r
        for cname, use in [("none", False), ("oracle", True)]:
            inj = {}
            if use:
                for l in layers:
                    inj[l] = dict(mode="lr", tgt=sIF[l], U=Ud[l])
            lp, _ = run(mb, hb, ids, len(p), n, inj=inj)
            st = torch.stack(kl_stats(lpIF, lp, tgt), 1)
            acc[cname].append(torch.cat([st, torch.full((n, 1), float(d["probe"]))], 1))
        print(f"[inject] {k + 1}/{len(testD)} {time.time() - t0:.0f}s", flush=True)
    res = {}
    for c, v in acc.items():
        v = torch.cat(v); pr = v[:, 2].bool()
        res[c] = dict(kl=v[:, 0].mean().item(), top1=v[:, 1].mean().item(),
                      kl_probe=v[pr, 0].mean().item(), kl_nonprobe=v[~pr, 0].mean().item())
    json.dump(res, open(f"{a.out}/oracle.json", "w"), indent=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base"); ap.add_argument("--inst"); ap.add_argument("--dialogs")
    ap.add_argument("--out"); ap.add_argument("--stage", default="all"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu_i", type=int, default=0); ap.add_argument("--gpu_b", type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = sorted([json.loads(l) for f in sorted(glob.glob(a.dialogs)) for l in open(f)], key=lambda d: d["id"])
    if a.limit: D = D[:a.limit]
    st = a.stage.split(",") if a.stage != "all" else ["teacher", "collect", "inject"]
    for name, fn in [("teacher", lambda: stage_teacher(a, D)), ("collect", lambda: stage_collect(a, D)),
                     ("analyze", lambda: stage_analyze(a)), ("inject", lambda: stage_inject(a, D))]:
        if name in st:
            fn(); gc.collect(); torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
