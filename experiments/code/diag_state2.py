"""Samantha G2 v2 诊断（顾问 R2 第 7 条）：查询式读出的向量里有没有 profile 事实？
对每条 test 对话：
  S = dw(历史逐 token 特征)；          # 训练后的写入端
  h_q = final_user 末 token 的 base hidden（各注入层）；
  r_l = Sᵀ·(W_q,l h_q)；             # 查询式读出向量（层 l）
线性 probe：r（7 层拼接）→ city / pet 分类，对比 state2 原始特征（mean 池化）与多数类。
若原始特征可解码而 r 不可 → 写入/读出丢了事实（修 dw/rp）；
若 r 可解码 → 事实在 router 里，问题在注入端（f_l 冻结太死 / W_o 学不动）。
用法: python diag_state2.py --base $M/Qwen2.5-7B --data results/r_qwen25_v2 \
        --g2 runs/g2v2_train/nets_best.pt --gpu 4
"""
import argparse, glob, json
import torch, torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"

def text_base(d):
    s = HEADER
    for t in d["turns"][-1:]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s + f"用户：{d['final_user']}\nSamantha："

def find_sub(ids, sub):
    for i in range(len(ids) - len(sub), -1, -1):
        if ids[i:i + len(sub)] == sub: return i
    return max(0, len(ids) - len(sub) - 1)

def probe(X, y, ncls, dev, epochs=200, lr=1e-2):
    n = len(y); idx = torch.randperm(n, generator=torch.Generator().manual_seed(7))
    tr, te = idx[: int(n * 0.8)], idx[int(n * 0.8):]
    clf = nn.Linear(X.shape[1], ncls).to(dev)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-3)
    for ep in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(clf(X[tr].to(dev)), y[tr].to(dev))
        loss.backward(); opt.step()
    with torch.no_grad():
        pred = clf(X[te].to(dev)).argmax(-1).cpu()
    maj = torch.bincount(y[tr]).float(); maj = (maj / maj.sum()).max().item()
    return (pred == y[te]).float().mean().item(), maj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--g2", required=True); ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--sub", type=int, default=0)   # 均匀子样本数；0=全量
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                             device_map={"": a.gpu}).eval()
    L = len(m.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    dim = m.config.hidden_size
    from train_g2v2 import DeltaWrite, ReadProj
    S2 = torch.load(f"{a.data}/g2state2.pt", map_location="cpu")
    state2 = S2["state2"]
    ck = torch.load(a.g2, map_location="cpu")
    hist_dim = state2[next(iter(state2))].shape[-1]
    dw = DeltaWrite(hist_dim).to(dev); dw.load_state_dict(ck["dw"]); dw.eval()
    rp = nn.ModuleList([ReadProj(dim) for _ in layers]).to(dev)
    rp.load_state_dict(ck["rp"]); rp.eval()

    D = sorted([json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)],
               key=lambda d: d["id"])
    D = [d for d in D if d["id"] in state2]
    if a.sub: D = D[::max(1, len(D) // a.sub)]   # 均匀子样本（n 不足时避免欠定）
    cities = sorted({d["profile"]["city"] for d in D})
    pets = sorted({d["profile"]["pet"][0] for d in D})
    cy = {c: k for k, c in enumerate(cities)}; py = {p: k for k, p in enumerate(pets)}
    y_city = torch.tensor([cy[d["profile"]["city"]] for d in D])
    y_pet = torch.tensor([py[d["profile"]["pet"][0]] for d in D])

    Rr, Xmean = [], []
    with torch.no_grad():
        for d in D:
            ids = tok(text_base(d), add_special_tokens=True).input_ids
            sub = tok(d["final_user"], add_special_tokens=False).input_ids
            qi = find_sub(ids, sub) + len(sub) - 1        # 问题末 token 位置
            out = m(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True)
            hq = [out.hidden_states[l][0, qi].float() for l in layers]   # 各注入层
            S = dw(state2[d["id"]].to(dev).float())
            rs = [rp[i](h[None], S)[0] for i, h in enumerate(hq)]       # 查询读出向量
            Rr.append(torch.stack(rs))        # [n_layers, dim]
            Xmean.append(state2[d["id"]].float().mean(0))
            if len(Rr) % 500 == 0: print(f"{len(Rr)}/{len(D)}", flush=True)
    Rr = torch.stack(Rr); Xm = torch.stack(Xmean)      # [N, n_layers, dim]
    print(f"n={len(D)} cities={len(cities)} pets={len(pets)}", flush=True)
    feats = [("readout_r_all", Rr.reshape(len(Rr), -1))]
    feats += [(f"readout_r_L{layers[i]}", Rr[:, i]) for i in range(len(layers))]
    feats += [("state2_mean", Xm)]
    for name, X in feats:
        for task, y, nc in [("city", y_city, len(cities)), ("pet", y_pet, len(pets))]:
            acc, maj = probe(X, y, nc, dev)
            print(f"{name:14s} {task:5s} acc={acc:.3f} (majority={maj:.3f}, random={1/nc:.3f})", flush=True)

if __name__ == "__main__":
    main()
