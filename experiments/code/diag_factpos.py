"""Samantha B5 验证：读出向量在「预测事实名字 token」的位置（与训练正则同位置）是否可解码事实。

与 diag_state2.py 的区别：诊断位置从 final_user 末 token（预测 reply 首 token 的时刻）
改为 reply 内事实名字首 token 前一位（B5 训练正则的位置）——若 B5 教会读出在需要事实的
位置检索，此处 r 应恢复可解码性；若仍不可解码 → 读出监督本身不够，需 B2（查询升级）。
对照：同一子集上的原始特征 state2_mean（公平对照，旧诊断的 19.9%/71.2% 是全量口径）。
用法: python diag_factpos.py --base $M/Qwen2.5-7B --data results/r_qwen25_v2 \
        --g1 runs/g1_train/nets_best.pt --g2 runs/g2v3_g0_freg/nets_best.pt --gpu 6
"""
import argparse, glob, json
import torch, torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_g2v2 import DeltaWrite, ReadProj, Bottleneck, TrainHooks, prefix_ids_bs
from diag_state2 import probe

def find_sub(seq, sub):
    return next((i for i in range(len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub), -1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--g1", required=True); ap.add_argument("--g2", required=True)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=6)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                             device_map={"": a.gpu}).eval()
    L = len(m.model.layers); layers = sorted(set(range(1, L - 2, 4))); dim = m.config.hidden_size
    S2 = torch.load(f"{a.data}/g2state2.pt", map_location="cpu"); state2 = S2["state2"]
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.data}/teacher.json"))}
    ck = torch.load(a.g2, map_location="cpu")
    hist_dim = state2[next(iter(state2))].shape[-1]
    fnet = nn.ModuleList([Bottleneck(dim, a.rank) for _ in layers])
    fnet.load_state_dict(torch.load(a.g1, map_location="cpu"))
    dw = DeltaWrite(hist_dim).to(dev); dw.load_state_dict(ck["dw"]); dw.eval()
    rp = nn.ModuleList([ReadProj(dim) for _ in layers]).to(dev); rp.load_state_dict(ck["rp"]); rp.eval()
    fnet.to(dev).float()
    nets = {l: (lambda h, S, i=i: fnet[i](h) + (rp[i](h, S) if S is not None else torch.zeros_like(h)))
            for i, l in enumerate(layers)}
    hooks = TrainHooks(m, nets)

    D = sorted([json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)],
               key=lambda d: d["id"])
    D = [d for d in D if d["id"] in state2 and d["id"] in T]
    items = []                                            # (d, k, pos)：pos=名字首 token 前一位
    for d in D:
        for k, name in (("city", d["profile"]["city"]), ("pet", d["profile"]["pet"][0])):
            ids = tok(name, add_special_tokens=False).input_ids
            p = find_sub(T[d["id"]], ids)
            if p > 0: items.append((d, k, p - 1))
    print(f"fact items: city {sum(1 for _, k, _ in items if k == 'city')}, "
          f"pet {sum(1 for _, k, _ in items if k == 'pet')}", flush=True)

    Rr, Xm = [], []
    with torch.no_grad():
        for d, k, pos in items:
            r = T[d["id"]]; n = len(r)
            pfx = prefix_ids_bs(tok, d); p = len(pfx)
            hooks.sl = slice(p - 1, p - 1 + n)             # reply 段注入（与训练同构）
            hooks.S = dw(state2[d["id"]].to(dev).float())
            m(input_ids=torch.tensor([pfx + r], device=dev))
            # 索引对齐：训练 reply-only 前向 last_r[j]=reply[j] 处查询；full 前向 last_r[j]=
            # 绝对位置 p-1+j → 预测 reply 名字首 token 的查询 = last_r[pos+1]
            Rr.append(torch.stack([rp[i].last_r[pos + 1] for i in range(len(layers))]).cpu())
            Xm.append(state2[d["id"]].float().mean(0))
            hooks.sl = None; hooks.S = None
            if len(Rr) % 100 == 0: print(f"{len(Rr)}/{len(items)}", flush=True)
    Rr = torch.stack(Rr); Xm = torch.stack(Xm)            # [N, n_layers, 1024]

    for k in ["city", "pet"]:
        idx = [i for i, (_, kk, _) in enumerate(items) if kk == k]
        cities = sorted({d["profile"]["city"] for d, kk, _ in items if kk == "city"})
        pets = sorted({d["profile"]["pet"][0] for d, kk, _ in items if kk == "pet"})
        cls, nc = (cities, len(cities)) if k == "city" else (pets, len(pets))
        gety = (lambda d: d["profile"]["city"]) if k == "city" else (lambda d: d["profile"]["pet"][0])
        y = torch.tensor([cls.index(gety(items[i][0])) for i in idx])
        Xs = [("r_all", Rr[idx].reshape(len(idx), -1)),
              ("r_L0", Rr[idx][:, 0]),
              ("state2_mean", Xm[idx])]
        for name, X in Xs:
            acc, maj = probe(X, y, nc, dev)
            print(f"{k:5s} {name:12s} acc={acc:.3f} (majority={maj:.3f}, random={1/nc:.3f})", flush=True)

if __name__ == "__main__":
    main()
