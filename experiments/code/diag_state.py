"""Samantha G2 失败诊断：GRU 状态里到底有没有 profile 事实？
两问：
  1) 原始特征（layer-13 pooled 的 mean）能否线性解码事实？
  2) 训练后的 GRU 状态能否线性解码事实？
若 (1) 有 (2) 无 → GRU 读取器丢了信息（修状态提取）；
若 (1)(2) 都有 → g_l(s) 加性结构用不上（修注入结构，FiLM/joint）；
若 (1) 就无 → layer-13 pooled 特征本身不含事实（换层/去池化/多层）。
任务：s → 城市分类（16 类）+ 宠物类型分类（10 类）。
用法: python diag_state.py --data results/r_qwen25_v2 --g2 runs/g2_train/nets_best.pt --gpu 4
"""
import argparse, glob, json
import torch, torch.nn as nn
import torch.nn.functional as F

def probe(X, y, ncls, dev, epochs=200, lr=1e-2):
    n = len(y); idx = torch.randperm(n)
    tr, te = idx[: int(n * 0.8)], idx[int(n * 0.8):]
    clf = nn.Linear(X.shape[1], ncls).to(dev)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-3)
    for ep in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(clf(X[tr].to(dev)), y[tr].to(dev))
        loss.backward(); opt.step()
    with torch.no_grad():
        pred = clf(X[te].to(dev)).argmax(-1).cpu()
    acc = (pred == y[te]).float().mean().item()
    maj = torch.bincount(y[tr]).float(); maj = (maj / maj.sum()).max().item()
    return acc, maj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--g2", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    S = torch.load(f"{a.data}/g2state.pt", map_location="cpu")
    state = S["state"]
    D = {d["id"]: d for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f) for d in [json.loads(l)]}
    ids = [i for i in state if i in D]
    cities = sorted({D[i]["profile"]["city"] for i in ids})
    pets = sorted({D[i]["profile"]["pet"][0] for i in ids})
    cy = {c: k for k, c in enumerate(cities)}
    py = {p: k for k, p in enumerate(pets)}
    y_city = torch.tensor([cy[D[i]["profile"]["city"]] for i in ids])
    y_pet = torch.tensor([py[D[i]["profile"]["pet"][0]] for i in ids])
    # 特征 1：原始 pooled mean
    Xmean = torch.stack([state[i].float().mean(0) for i in ids])
    # 特征 2：训练后的 GRU 状态
    ck = torch.load(a.g2, map_location="cpu")
    gru = nn.GRU(Xmean.shape[1], 512, batch_first=True).to(dev)
    gru.load_state_dict(ck["gru"]); gru.eval()
    Xs = []
    with torch.no_grad():
        for i in ids:
            seq = state[i].to(dev).float().unsqueeze(0)
            Xs.append(gru(seq)[1][-1][0].cpu())
    Xgru = torch.stack(Xs)
    print(f"n={len(ids)} cities={len(cities)} pets={len(pets)}", flush=True)
    for name, X in [("mean_pooled", Xmean), ("gru_state", Xgru)]:
        for task, y, nc in [("city", y_city, len(cities)), ("pet", y_pet, len(pets))]:
            acc, maj = probe(X, y, nc, dev)
            print(f"{name:12s} {task:5s} acc={acc:.3f} (majority={maj:.3f}, random={1/nc:.3f})", flush=True)

if __name__ == "__main__":
    main()
