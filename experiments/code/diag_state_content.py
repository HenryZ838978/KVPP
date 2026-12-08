"""Samantha 病灶定位诊断：矩阵状态 S 里到底写没写进事实？

绕过训练出来的查询 W_q，直接用「事实名字 token 自己的写入键」k_f = normalize(W_k(h_name))
查询 S：r_f = Sᵀ k_f，线性 probe r_f → city/pet。
  - acc 高 → 写入端把事实存成了键值关联，缺的只是 W_q 学不会从当前 token 生成查询
    → 病灶在查询端，B2（查询升级）/查询监督有理；
  - acc 低 → 写入端根本没把事实写成分离形式（delta rule 覆盖/干扰）→ 病灶在写入端，
    B3（turn 边界）/写入监督优先。
对照：名字 token 的原始特征 v_name = rms_norm(W_v(h_name))（跳过 S，直接读该 token 的值）。
做法：历史 token 序列 = HEADER+【背景资料】system+turns[:-1]（与 g2_state2 完全同口径），
名字 token 位置在序列中用 find_sub 定位（city/pet 名字先出现在 profile 段）。
用法: python diag_state_content.py --data results/r_qwen25_v2 --g2 runs/g2v3_g0_freg/nets_best.pt --gpu 6
"""
import argparse, glob, json
import torch, torch.nn as nn
import torch.nn.functional as F

from train_g2v2 import DeltaWrite
from g2_state2 import text_trunc
from diag_state2 import probe

def find_sub(seq, sub):
    return next((i for i in range(len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub), -1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--g2", required=True)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--sub", type=int, default=0)      # 均匀子样本；0=全量
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)

    S2 = torch.load(f"{a.data}/g2state2.pt", map_location="cpu")
    state2 = S2["state2"]
    ck = torch.load(a.g2, map_location="cpu")
    hist_dim = state2[next(iter(state2))].shape[-1]
    dw = DeltaWrite(hist_dim).to(dev); dw.load_state_dict(ck["dw"]); dw.eval()

    D = sorted([json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)],
               key=lambda d: d["id"])
    D = [d for d in D if d["id"] in state2]
    if a.sub: D = D[::max(1, len(D) // a.sub)]

    Rq, Rv, Rs_mean, Y = [], [], [], []
    miss = 0
    with torch.no_grad():
        for d in D:
            h = state2[d["id"]].to(dev).float()          # [T, hist_dim]
            T = h.shape[0]
            k = F.normalize(dw.W_k(h).view(T, dw.H, dw.dk), dim=-1)
            v = F.rms_norm(dw.W_v(h).view(T, dw.H, dw.dv), (dw.dv,))
            S = dw(h)                                     # [H, dk, dv]
            # 事实名字 token 的历史位置：在 g2_state2 同款历史序列里找
            #（名字首次出现在 system【背景资料】段，即历史开头；BS 短窗前缀里没有这段）
            hist_ids = tok(text_trunc(d), add_special_tokens=True).input_ids
            feats = []
            for name in (d["profile"]["city"], d["profile"]["pet"][0]):
                ids = tok(name, add_special_tokens=False).input_ids
                p = find_sub(hist_ids[:T], ids)           # 只在历史段里找（profile 在开头）
                if p < 0:
                    feats.append(None); continue
                kf = k[p]                                 # [H, dk] 名字 token 的键
                rf = torch.einsum('hd,hdv->hv', kf, S)    # [H, dv] 绕过 W_q 的检索
                feats.append((rf.flatten(), v[p].flatten(), k[p].flatten()))
            if any(f is None for f in feats): miss += 1; continue
            Rq.append(torch.cat([f[0] for f in feats]))   # S 检索特征
            Rv.append(torch.cat([f[1] for f in feats]))   # 名字 token 的值（跳过 S 对照）
            Rs_mean.append(h.mean(0).cpu())
            Y.append(d)
            if len(Rq) % 500 == 0: print(f"{len(Rq)}/{len(D)}", flush=True)
    print(f"n={len(Rq)} (名字未在历史中定位 {miss} 条)", flush=True)
    Xq = torch.stack(Rq).cpu(); Xv = torch.stack(Rv).cpu(); Xm = torch.stack(Rs_mean)

    cities = sorted({d["profile"]["city"] for d in D})
    pets = sorted({d["profile"]["pet"][0] for d in D})
    cy = {c: i for i, c in enumerate(cities)}; py = {p: i for i, p in enumerate(pets)}
    y_city = torch.tensor([cy[d["profile"]["city"]] for d in Y])
    y_pet = torch.tensor([py[d["profile"]["pet"][0]] for d in Y])

    for name, X in [("S_retrieve_key", Xq), ("v_name_direct", Xv), ("state2_mean", Xm)]:
        for task, y, nc in [("city", y_city, len(cities)), ("pet", y_pet, len(pets))]:
            acc, maj = probe(X, y, nc, dev)
            print(f"{name:16s} {task:5s} acc={acc:.3f} (majority={maj:.3f}, random={1/nc:.3f})", flush=True)

if __name__ == "__main__":
    main()
