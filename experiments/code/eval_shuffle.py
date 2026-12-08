"""Samantha G2 v3 补充对照（Q3 选项 A 实证版）：乱序历史写入。

目的：判据 b 失败（错配比 G1 好 6.3%）的归因——错配状态携带的是另一条真实对话。
  - 乱序（token 维 shuffle）也有 ~6% 增益 → 增益不依赖写入内容顺序/结构，纯参数容量；
  - 乱序明显更差、接近 G1 → 增益需要真实对话结构（域适应先验），错配对照确实在报它。

实现：复用 train_g2v2 的模型与 eval_full，仅把 state2 特征沿 token 维做固定种子置换再写入。
用法: python eval_shuffle.py --base $M/Qwen2.5-7B --inst $M/Qwen2.5-7B-Instruct \
        --data results/r_qwen25_v2 --g1 runs/g1_train/nets_best.pt --g2 runs/g2v3_g0/nets_best.pt \
        --gpu 2 --gpu_i 3
"""
import argparse, glob, json, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_g2v2 import DeltaWrite, ReadProj, Bottleneck, TrainHooks, eval_full, prefix_ids_bs, prefix_ids_i

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--inst", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--g1", required=True)
    ap.add_argument("--g2", required=True)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8); ap.add_argument("--dk", type=int, default=128)
    ap.add_argument("--out", default="runs/g2v3_g0")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--gpu_i", type=int, default=1)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"; dev_i = f"cuda:{a.gpu_i}"
    tok = AutoTokenizer.from_pretrained(a.base)
    tok_i = AutoTokenizer.from_pretrained(a.inst)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                                device_map={"": a.gpu}).eval()
    for p in base.parameters(): p.requires_grad_(False)
    L = len(base.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    dim = base.config.hidden_size

    C = torch.load(f"{a.data}/g1collect.pt", map_location="cpu")
    meta, tvals, tidx = C["meta"], C["tvals"], C["tidx"]
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.data}/teacher.json"))}
    S2 = torch.load(f"{a.data}/g2state2.pt", map_location="cpu")
    state2 = S2["state2"]
    hist_dim = state2[next(iter(state2))].shape[-1]

    fnet = nn.ModuleList([Bottleneck(dim, a.rank) for _ in layers])
    fnet.load_state_dict(torch.load(a.g1, map_location="cpu"))
    dw = DeltaWrite(hist_dim, a.heads, a.dk, a.dk, decay="none")
    rp = nn.ModuleList([ReadProj(dim, a.heads, a.dk, a.dk) for _ in layers])
    ck = torch.load(a.g2, map_location="cpu")
    dw.load_state_dict(ck["dw"]); rp.load_state_dict(ck["rp"])
    fnet.to(dev).float(); dw.to(dev).float(); rp.to(dev).float()
    nets = {l: (lambda h, S, i=i: fnet[i](h) + (rp[i](h, S) if S is not None else torch.zeros_like(h)))
            for i, l in enumerate(layers)}
    hooks = TrainHooks(base, nets)

    D = sorted([json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)],
               key=lambda d: d["id"])
    te = [d for d in D if d["id"] % 10 == 0]
    print(f"test {len(te)}", flush=True)

    g = torch.Generator().manual_seed(a.seed)

    def build_state(d):
        h = state2[d["id"]].to(dev).float()
        perm = torch.randperm(h.shape[0], generator=g)      # token 维乱序（固定种子）
        with torch.no_grad():
            return dw(h[perm])

    mi = AutoModelForCausalLM.from_pretrained(a.inst, dtype=torch.bfloat16,
                                              device_map={"": a.gpu_i}).eval()
    r = eval_full(mi, base, hooks, tok_i, tok, T, te, dev, dev_i, build_state)
    res = dict(kl=sum(x["kl"] for x in r) / len(r),
               kl_probe=sum(x["kl"] for x in r if x["probe"]) / max(1, sum(1 for x in r if x["probe"])),
               kl_nonprobe=sum(x["kl"] for x in r if not x["probe"]) / max(1, sum(1 for x in r if not x["probe"])),
               top1=sum(x["t1"] for x in r) / len(r))
    out = dict(cond="g2_shuffle", seed=a.seed, **res)
    json.dump(out, open(f"{a.out}/eval_shuffle.json", "w"), indent=1)
    json.dump(r, open(f"{a.out}/eval_shuffle_rows.json", "w"))
    print(json.dumps(out, indent=1), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
