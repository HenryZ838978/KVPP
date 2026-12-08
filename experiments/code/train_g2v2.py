"""Samantha G2 v2 训练（顾问 R2）：矩阵状态 + 逐 token 查询读出（gated DeltaNet）。
结构（PREREG R4）：
  写入端：被截上下文逐 token 特征（层14+21 拼接，g2_state2.py 预计算，不池化）
    → W_k/W_v 投影多头，gated delta rule（fla chunk 内核）→ 矩阵状态 S [H, dk, dv]。
  读出端：注入层 l 的当前 token hidden h_t → q = W_q h_t（l2 归一），r = Sᵀq，
    delta_l = f_l(h_t) + W_{o,l} r（W_o 零初始化 → 起步等价 G1；f_l 冻结热启动自 G1）。
  loss = w_t 加权 teacher top-64 KL + 尾桶，w_t = 1 + α·KL_t(IF‖IS)（is_weights.py 离线）。
eval 四条件（none/G1/G2真/G2错配）与判据 a/b/c/d 与 v1 完全相同（PREREG §4 原样）。
用法: python train_g2v2.py --base $M/Qwen2.5-7B --inst $M/Qwen2.5-7B-Instruct \
        --data results/r_qwen25_v2 --g1 runs/g1_train/nets_best.pt --out runs/g2v2_train \
        --alpha 0.0 --epochs 2 --gpu 2 --gpu_i 6
"""
import argparse, glob, json, math, os, time
import torch, torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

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
                                  enable_thinking=False)   # Qwen3 no-thinking 口径（train_g1.py/g1_data_q3.py 同；
    return tok(txt, add_special_tokens=False).input_ids    #  已验证对 qwen25 模板输出无影响，见 PROGRESS 14:53）

class Bottleneck(nn.Module):
    def __init__(self, dim, rank, hidden=1024, in_dim=None):
        super().__init__()
        in_dim = in_dim or dim
        self.up = nn.Linear(in_dim, hidden); self.mid = nn.Linear(hidden, rank)
        self.dn = nn.Linear(rank, dim)
        nn.init.zeros_(self.dn.weight); nn.init.zeros_(self.dn.bias)
    def forward(self, h):
        return self.dn(F.gelu(self.mid(F.gelu(self.up(h)))))

class DeltaWrite(nn.Module):
    """被截上下文逐 token → 多头矩阵状态（gated delta rule，fla chunk 内核）。
    decay 模式（R3 修复 v2 的初始化 bug——exp(-0.05)×730token≈1.4e-16 把历史全忘）：
      std:  每 token 保留 exp(-5e-4)（整段 730 token 累积保留 ≈0.69）
      norm:  g = -softplus(W_g(h))/T，按序列长度归一化（长短对话总衰减可比）
      none:  g ≡ 0，纯 delta rule 无遗忘（记忆能力上界）
    """
    def __init__(self, in_dim, H=8, dk=128, dv=128, decay="std", beta_init=1.0):
        super().__init__()
        self.H, self.dk, self.dv = H, dk, dv
        self.decay = decay
        self.W_k = nn.Linear(in_dim, H * dk)
        self.W_v = nn.Linear(in_dim, H * dv)
        self.W_g = nn.Linear(in_dim, H)     # log-space decay（经 -softplus 恒 ≤0）
        self.W_b = nn.Linear(in_dim, H)     # 写入强度 beta
        # 初始整段累积保留 ~0.6：std → 每 token 5e-4；norm → softplus(bias)≈0.51（除以 T 后）
        nn.init.constant_(self.W_g.bias, math.log(math.expm1(5e-4)) if decay == "std"
                          else math.log(math.expm1(0.51)))
        if decay == "none":
            nn.init.zeros_(self.W_g.weight); nn.init.zeros_(self.W_g.bias)
        nn.init.constant_(self.W_b.bias, beta_init)   # R5：默认轻写入弱覆盖，由模型学在哪调大
        self.last_g = None                  # 健康检查用（[T, H] log decay）
        self.last_k = None                  # B6 用（[T, H, dk] 写入键）
    def forward(self, h, initial_state=None):   # h: [T, in_dim] fp32；initial_state: [H,dk,dv]（P3 流式增量）
        T = h.shape[0]
        k = F.normalize(self.W_k(h).view(T, self.H, self.dk), dim=-1)
        v = F.rms_norm(self.W_v(h).view(T, self.H, self.dv), (self.dv,))  # 写入能量受控
        if self.decay == "none":
            g = torch.zeros(T, self.H, device=h.device, dtype=h.dtype)
        else:
            g = -F.softplus(self.W_g(h))    # log decay ≤ 0，长序列不可能爆炸
            if self.decay == "norm":
                g = g / T                    # 按序列长度归一化，总衰减 exp(-c) 与长度无关
        self.last_g = g
        self.last_k = k
        beta = torch.sigmoid(self.W_b(h))
        q = k                              # 占位查询（不影响 final_state）
        _, S = chunk_gated_delta_rule(q[None], k[None], v[None], g[None], beta[None],
                                       output_final_state=True, initial_state=initial_state)
        return S[0]                         # [H, dk, dv]

class ReadProj(nn.Module):
    """当前 token hidden 查询矩阵状态。W_o 零初始化 → 起步等价 G1。"""
    def __init__(self, dim, H=8, dk=128, dv=128):
        super().__init__()
        self.H, self.dk, self.dv = H, dk, dv
        self.W_q = nn.Linear(dim, H * dk)
        self.W_o = nn.Linear(H * dv, dim)
        nn.init.zeros_(self.W_o.weight); nn.init.zeros_(self.W_o.bias)
        self.last_r = None                  # 供事实头正则读取（[n, H*dv]）
    def forward(self, h, S):                # h: [n, dim], S: [H, dk, dv]
        q = F.normalize(self.W_q(h).view(-1, self.H, self.dk), dim=-1)
        r = torch.einsum('nhd,hdv->nhv', q, S).reshape(-1, self.H * self.dv)
        self.last_r = r
        return self.W_o(r)                  # [n, dim]

class TrainHooks:
    """decoder 层输出 hook，注入 reply 段。nets: {layer: fn(h_slice[n,dim], S) -> [n,dim]}。"""
    def __init__(self, model, nets):
        self.layers = model.model.layers
        self.nets = dict(nets)
        self.sl = None; self.S = None
        self.hs = [ly.register_forward_hook(self._mk(i)) for i, ly in enumerate(self.layers)]
    def _mk(self, i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.sl is not None and i in self.nets:
                h = h.clone()
                x = h[0, self.sl]
                d = self.nets[i](x.float(), self.S)
                h[0, self.sl] = (x + d).to(h.dtype)
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h
        return hook

def topk_kl_w(lp_s, tvals, tidx, w):
    """逐 token top-64 KL + 尾桶，按 w_t 加权平均（w=1 即 v1 口径）。"""
    ls = lp_s.gather(-1, tidx)
    main = (tvals.exp() * (tvals - ls)).sum(-1)
    p_tail = (1 - tvals.exp().sum(-1)).clamp(min=1e-6)
    mask = torch.zeros_like(lp_s, dtype=torch.bool).scatter(-1, tidx, True)
    s_tail = torch.logsumexp(lp_s.masked_fill(mask, -3e38), -1).exp().clamp(min=1e-12)
    per = main + p_tail * (torch.log(p_tail) - torch.log(s_tail))
    return (w * per).sum() / w.sum()

def eval_full(mi, mb, hooks, tok_i, tok_b, T, D, dev, dev_i, state_fn):
    """全词表 KL + top1（不加权，与 oracle.json 同口径）；state_fn(d) -> S 或 None。"""
    rows = []
    with torch.no_grad():
        for d in D:
            r = T[d["id"]]; n = len(r)
            pI = prefix_ids_i(tok_i, d)
            lpIF = F.log_softmax(mi(input_ids=torch.tensor([pI + r], device=dev_i))
                                 .logits[0, len(pI) - 1:len(pI) - 1 + n].float(), -1).to(dev)
            pfx = prefix_ids_bs(tok_b, d); p = len(pfx); ids = pfx + r
            hooks.sl = slice(p - 1, p - 1 + n)
            hooks.S = state_fn(d)
            lp = F.log_softmax(mb(input_ids=torch.tensor([ids], device=dev))
                               .logits[0, p - 1:p - 1 + n].float(), -1)
            kl = (lpIF.exp() * (lpIF - lp)).sum(-1)
            t1 = (lpIF.argmax(-1) == lp.argmax(-1)).float()
            rows.append(dict(id=d["id"], probe=bool(d["probe"]), turns=len(d["turns"]),
                             kl=kl.mean().item(), t1=t1.mean().item()))
            hooks.S = None; hooks.sl = None
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--inst", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--g1", required=True)
    ap.add_argument("--state2", default="")               # B3：标记版特征文件（默认 {data}/g2state2.pt）
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8); ap.add_argument("--dk", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=0.0)   # w_t = 1 + alpha*KL(IF||IS)
    ap.add_argument("--fact_reg", type=float, default=0.0)  # 辅助事实头权重（R2 第 6 条）
    ap.add_argument("--read_reg", type=float, default=0.0)  # B7：读出端 CE（reply 首位置 r→事实，探针对话）
    ap.add_argument("--read_pos", type=int, default=3)   # B7：读出正则覆盖的 reply 前 N 个位置
    ap.add_argument("--unfreeze_f", type=int, default=0)   # 解冻 f_l 联合微调（R2 第 3 条）
    ap.add_argument("--decay", default="std", choices=["std", "norm", "none"])  # R3 修复
    ap.add_argument("--beta_init", type=float, default=1.0)   # R5：写入强度 bias 初始化
    ap.add_argument("--zero_state", type=int, default=0)      # R5：零状态同参数对照（S≡0）
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--gpu_i", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval_only", type=int, default=0)
    ap.add_argument("--final_test", default="")   # R9：final_test id 列表 json（train 剔除、te 替换）
    ap.add_argument("--resume", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    assert a.read_reg <= 0 or a.fact_reg > 0, "read_reg 需与 fact_reg 同用（共享事实头）"
    dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    tok_i = AutoTokenizer.from_pretrained(a.inst)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": a.gpu}).eval()
    for p in base.parameters(): p.requires_grad_(False)
    L = len(base.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    dim = base.config.hidden_size

    C = torch.load(f"{a.data}/g1collect.pt", map_location="cpu")
    meta, tvals, tidx = C["meta"], C["tvals"], C["tidx"]
    S2 = torch.load(a.state2 or f"{a.data}/g2state2.pt", map_location="cpu")
    state2, pairs = S2["state2"], S2["pairs"]
    hist_dim = state2[next(iter(state2))].shape[-1]
    IS = torch.load(f"{a.data}/is_kl.pt", map_location="cpu")
    print(f"hist_dim={hist_dim} layers={layers}", flush=True)

    # f_l（G1 热启动）+ 写入端 + 每层读出投影。--unfreeze_f 1 时解冻 f_l 联合微调（R2 第 3 条后手）。
    fnet = nn.ModuleList([Bottleneck(dim, a.rank) for _ in layers])
    fnet.load_state_dict(torch.load(a.g1, map_location="cpu"))
    fnet_eval = None
    if a.unfreeze_f:                       # eval 的 g1 对照用冻结 G1 原版，避免判据 b/d 对照漂移
        fnet_eval = nn.ModuleList([Bottleneck(dim, a.rank) for _ in layers])
        fnet_eval.load_state_dict(fnet.state_dict())
        fnet_eval.to(dev).float()
    for p in fnet.parameters(): p.requires_grad_(not bool(a.unfreeze_f))
    dw = DeltaWrite(hist_dim, a.heads, a.dk, a.dk, decay=a.decay, beta_init=a.beta_init)
    rp = nn.ModuleList([ReadProj(dim, a.heads, a.dk, a.dk) for _ in layers])
    nets = {l: (lambda h, S, i=i: fnet[i](h) + (rp[i](h, S) if S is not None else torch.zeros_like(h)))
            for i, l in enumerate(layers)}
    to_train = nn.ModuleList([dw, rp]).to(dev)
    fnet.to(dev).float()
    if a.unfreeze_f:
        to_train.append(fnet)               # 进 optimizer / clip_grad / 保存
    opt = torch.optim.AdamW([p for p in to_train.parameters() if p.requires_grad], lr=a.lr,
                            weight_decay=0.01)

    D = sorted([json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)],
               key=lambda d: d["id"])
    if a.limit: D = D[:a.limit]
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.data}/teacher.json"))}
    segs, ids_in_order, start = [], [], 0
    for row in meta.tolist():
        if not ids_in_order or ids_in_order[-1] != row[0]:
            ids_in_order.append(row[0]); segs.append([start, None])
        start += 1
    for i in range(1, len(segs)): segs[i - 1][1] = segs[i][0]
    segs[-1][1] = len(meta)
    seg_of = {ids_in_order[i]: segs[i] for i in range(len(ids_in_order))}

    ds = [d for d in D if d["id"] in seg_of and d["id"] in state2 and d["id"] in IS]
    tr = [d for d in ds if d["id"] % 10 not in (0, 5)]
    va = [d for d in ds if d["id"] % 10 == 5]
    te = [d for d in ds if d["id"] % 10 == 0]
    if a.final_test:                                  # R9：final_test 切分（PREREG 2026-12-04 13:34:23）
        ft = set(json.load(open(a.final_test))["ids"])
        tr = [d for d in tr if d["id"] not in ft]     # 2408 条新 train
        te = [d for d in ds if d["id"] in ft]         # final_test 作为唯一评估集
        print(f"FINAL_TEST MODE: final_test_ids={a.final_test}", flush=True)
    print(f"train {len(tr)} val {len(va)} test {len(te)}", flush=True)

    # 事实头（B6：写入端检索正则）。B5（reply 内名字位置的 W_q 查询正则）已证无效——
    # diag_state_content 定位病灶在写入端：名字自己的键从 S 检索不到事实（v_name 100% 可分，
    # S_retrieve_key ≈ 随机）。B6 改为：r_f = Sᵀ k_name（用历史内名字 token 的写入键直接检索，
    # 不经过 W_q），CE(r_f → city/pet)——梯度同时指向 W_k（键）、W_v（值）、W_b（写入强度），
    # 直接教「把事实写进 S 且用名字键取回」。
    heads = None
    if a.fact_reg > 0:
        from g2_state2 import text_trunc
        cities = sorted({d["profile"]["city"] for d in ds})
        pets = sorted({d["profile"]["pet"][0] for d in ds})
        cy = {c: k for k, c in enumerate(cities)}; py = {p: k for k, p in enumerate(pets)}
        y_city = {d["id"]: cy[d["profile"]["city"]] for d in ds}
        y_pet = {d["id"]: py[d["profile"]["pet"][0]] for d in ds}
        nclass = dict(city=len(cities), pet=len(pets))
        heads = nn.ModuleDict({k: nn.Linear(a.heads * a.dk, v) for k, v in nclass.items()}).to(dev)
        yfacts = dict(city=y_city, pet=y_pet)
        def find_sub(seq, sub):
            return next((i for i in range(len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub), -1)
        fact_hist_pos = {}                             # id -> {k: 名字 token 在历史中的位置}
        for d in ds:
            hist_ids = tok(text_trunc(d), add_special_tokens=True).input_ids
            fp = {}
            for k, name in (("city", d["profile"]["city"]), ("pet", d["profile"]["pet"][0])):
                ids = tok(name, add_special_tokens=False).input_ids
                p = find_sub(hist_ids, ids)
                if p >= 0: fp[k] = p                    # 名字首 token 位置（在 system 段，历史开头）
            if fp: fact_hist_pos[d["id"]] = fp
        print(f"fact_hist_pos 覆盖 {len(fact_hist_pos)}/{len(ds)} 条（city "
              f"{sum('city' in v for v in fact_hist_pos.values())} / pet "
              f"{sum('pet' in v for v in fact_hist_pos.values())}）", flush=True)
    hooks = TrainHooks(base, nets)
    if heads is not None:
        opt.add_param_group({"params": list(heads.parameters())})
        print(f"fact_reg={a.fact_reg} read_reg={a.read_reg} "
              f"probe(train)={sum(bool(d['probe']) for d in tr)} "
              f"heads={ {k: m.out_features for k, m in heads.items()} }", flush=True)

    def build_state(d, mismatch=False, grad=False):
        if a.zero_state:                                 # R5：零状态同参数对照
            return torch.zeros(a.heads, a.dk, a.dk, device=dev)
        sid = pairs.get(d["id"], d["id"]) if mismatch else d["id"]
        h = state2[sid].to(dev).float()          # [T, hist_dim]
        if grad:
            return dw(h)
        with torch.no_grad():
            return dw(h)

    def run_one(d):
        r = T[d["id"]]; n = len(r)
        p = prefix_ids_bs(tok, d)
        hooks.sl = None; hooks.S = None
        with torch.no_grad():
            po = base(input_ids=torch.tensor([p], device=dev), use_cache=True)
        lp0 = F.log_softmax(po.logits[0, -1].float(), -1)
        hooks.sl = slice(0, n); hooks.S = build_state(d, grad=True)
        out = base(input_ids=torch.tensor([r], device=dev),
                   past_key_values=po.past_key_values, use_cache=False)
        lpr = F.log_softmax(out.logits[0].float(), -1)
        lp = torch.cat([lp0[None], lpr[:-1]])
        s, e = seg_of[d["id"]]
        w = 1.0 + a.alpha * IS[d["id"]].to(dev).clamp(min=0)   # [n]
        loss = topk_kl_w(lp, tvals[s:e].to(dev), tidx[s:e].to(dev), w)
        if heads is not None:
            fp = fact_hist_pos.get(d["id"], {})
            if fp:                                       # B6：名字键从 S 检索（不经 W_q）
                ces = []
                for fk, fpos in fp.items():
                    kp = dw.last_k[fpos]                 # [H, dk] 名字 token 的写入键
                    rf = torch.einsum('hd,hdv->hv', kp, hooks.S).flatten()
                    ces.append(F.cross_entropy(heads[fk](rf[None]),
                                                torch.tensor([yfacts[fk][d["id"]]], device=dev)))
                FACT_CE.append(sum(c.item() for c in ces) / len(ces))
                loss = loss + a.fact_reg * sum(ces) / len(ces)
        if a.read_reg > 0 and heads is not None and d["probe"]:
            # B7：读出端正则。数据实证：probe 问题的最后 user 轮 0/996 含名字——名字只在
            # 历史 profile 段，而 W_q 输入是短窗 h（只见 HEADER+最后 turn），名字键不可构造。
            # 故不教「名字键查询」，教 reply 首位置产生「能检索出事实的泛查询」（与 B6 的
            # 事实头共享，强制 r 与 Sᵀk_name 的可解码子空间对齐）。
            ces = []
            for i in range(len(rp)):
                r0 = rp[i].last_r[:a.read_pos]           # 前 read_pos 个 reply 位置（事实 token 多在 1–3）
                for fk in heads:
                    y = torch.full((r0.shape[0],), yfacts[fk][d["id"]], dtype=torch.long, device=dev)
                    ces.append(F.cross_entropy(heads[fk](r0), y))
            READ_CE.append(sum(c.item() for c in ces) / len(ces))
            loss = loss + a.read_reg * sum(ces) / len(ces)
        return loss

    step = 0; t0 = time.time(); best = float("inf")
    FACT_CE = []                                         # 事实头 CE（滑动统计，50 步打印）
    READ_CE = []                                         # B7 读出端 CE（同上）
    def ckpt_dict():
        ck = dict(dw=dw.state_dict(), rp=rp.state_dict())
        if a.unfreeze_f: ck["fnet"] = fnet.state_dict()
        if heads is not None: ck["heads"] = heads.state_dict()
        return ck
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu")
        dw.load_state_dict(ck["dw"]); rp.load_state_dict(ck["rp"])
        if a.unfreeze_f and "fnet" in ck:
            fnet.load_state_dict(ck["fnet"])
        print(f"loaded {a.resume}", flush=True)

    def health_check(tag, k=20):
        """R3 第 3 条：状态是否为空必须在训练前暴露。S.norm 与整段累积保留 exp(sum(g)) 中位数。"""
        sn, gr = [], []
        with torch.no_grad():
            for d in tr[:k]:
                S = dw(state2[d["id"]].to(dev).float())
                sn.append(S.norm().item())
                gr.append(dw.last_g.sum(0).exp().median().item())  # 每头整段累积保留
        sn.sort(); gr.sort()
        print(f"[health:{tag}] S.norm med={sn[len(sn)//2]:.4f} "
              f"exp(sum g) med={gr[len(gr)//2]:.3e} (n={len(sn)})", flush=True)

    if not a.eval_only:
        health_check("init")
    for ep in ([] if a.eval_only else range(a.epochs)):
        rng = torch.Generator().manual_seed(2000 + ep)
        order = torch.randperm(len(tr), generator=rng).tolist()
        for b0 in range(0, len(order), a.bs):
            batch = [tr[i] for i in order[b0:b0 + a.bs]]
            opt.zero_grad(); tot = 0.0
            for d in batch:
                l = run_one(d) / len(batch)
                l.backward(); tot += l.item()
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in to_train.parameters() if p.requires_grad], 1.0)
            opt.step(); step += 1
            if not (math.isfinite(tot) and bool(torch.isfinite(gn))):
                print(f"NON_FINITE at step {step}: loss={tot} gradnorm={gn}", flush=True)
                torch.save(ckpt_dict(), f"{a.out}/nets_crash.pt")
                raise SystemExit(1)
            if step % 50 == 0:
                extra = (f" factCE {sum(FACT_CE)/len(FACT_CE):.3f}" if FACT_CE else "")
                if READ_CE: extra += f" readCE {sum(READ_CE)/len(READ_CE):.3f}"
                print(f"ep{ep} step{step} loss {tot:.4f}{extra} {time.time() - t0:.0f}s", flush=True)
                FACT_CE.clear(); READ_CE.clear()
            if step % 300 == 0:
                to_train.eval()
                with torch.no_grad():
                    vl = sum(run_one(d).item() for d in va[:40]) / min(40, len(va))
                to_train.train()
                print(f"[val] step{step} KL {vl:.4f}", flush=True)
                health_check(f"step{step}")
                if vl < best:
                    best = vl
                    torch.save(ckpt_dict(), f"{a.out}/nets_best.pt")
    torch.save(ckpt_dict(), f"{a.out}/nets.pt")

    # ---- test 评估：none / G1 / G2真 / G2错配（判据与 v1 相同）----
    to_train.eval()
    mi = AutoModelForCausalLM.from_pretrained(a.inst, dtype=torch.bfloat16,
                                              device_map={"": a.gpu_i}).eval()
    dev_i = f"cuda:{a.gpu_i}"
    full_nets = hooks.nets
    _fe = fnet_eval if fnet_eval is not None else fnet   # g1 对照始终用冻结 G1 原版
    g1_nets = {l: (lambda h, S, i=i: _fe[i](h)) for i, l in enumerate(layers)}
    res, rows_all = {}, {}
    for cname in ["none", "g1", "g2_true", "g2_mismatch"]:
        if cname == "none":
            hooks.nets = {}; sfn = lambda d: None
        elif cname == "g1":
            hooks.nets = g1_nets; sfn = lambda d: None
        else:
            hooks.nets = full_nets
            sfn = lambda d, mm=(cname == "g2_mismatch"): build_state(d, mismatch=mm)
        r = eval_full(mi, base, hooks, tok_i, tok, T, te, dev, dev_i, sfn)
        res[cname] = dict(kl=sum(x["kl"] for x in r) / len(r),
                          kl_probe=sum(x["kl"] for x in r if x["probe"]) / max(1, sum(1 for x in r if x["probe"])),
                          kl_nonprobe=sum(x["kl"] for x in r if not x["probe"]) / max(1, sum(1 for x in r if not x["probe"])),
                          top1=sum(x["t1"] for x in r) / len(r))
        rows_all[cname] = r
        print(cname, res[cname], flush=True)
    kl_g1, kl_mm = res["g1"]["kl"], res["g2_mismatch"]["kl"]
    pr_true, pr_mm = res["g2_true"]["kl_probe"], res["g2_mismatch"]["kl_probe"]
    crit = dict(
        a_probe=bool(pr_true <= 0.9 * pr_mm),
        b_capacity=bool(kl_mm >= 0.97 * kl_g1),
        d_nonprobe=bool(res["g2_true"]["kl_nonprobe"] <= 1.05 * res["g1"]["kl_nonprobe"]),
    )
    def bucket(rows, lo, hi=None):
        xs = [x["kl"] for x in rows if x["turns"] >= lo and (hi is None or x["turns"] <= hi)]
        return sum(xs) / max(1, len(xs))
    g_long = bucket(rows_all["g2_mismatch"], 40) - bucket(rows_all["g2_true"], 40)
    g_short = (bucket(rows_all["g2_mismatch"], 9, 12) - bucket(rows_all["g2_true"], 9, 12))
    crit["c_longdepth"] = bool(g_long >= 0.5 * g_short)
    out = dict(alpha=a.alpha, decay=a.decay, unfreeze_f=a.unfreeze_f,
               beta_init=a.beta_init, zero_state=a.zero_state,
               conditions=res, gains=dict(long_turns_ge40=g_long, short_turns_9_12=g_short),
               criteria=crit, pass_g2=bool(crit["a_probe"] and crit["b_capacity"]))
    json.dump(out, open(f"{a.out}/eval.json", "w"), indent=1)
    json.dump([dict(cond=c, **x) for c in rows_all for x in rows_all[c]],
              open(f"{a.out}/eval_rows.json", "w"))
    print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
