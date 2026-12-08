"""C8 辅臂 B（GOAL_R2 §辅臂B / PREREG_R2 C8）：R1 冻结 delta-rule 状态 S → 训练投影器 → M 槽。

架构：主模型 Qwen3-8B（no-thinking）**全冻结、无 LoRA**；每轮
  wemb_t = P(S_{t-1})（可训投影器，S 来自 r2/runs/c8/state_S.pt，R1 冻结 dw/base 特征）
  mem_t = write_seg(seg_t token, wemb_t, past=None)（复用 H1 写步：段 token 位置 M..、
  写 token 位置 0..M-1 排段后，因果看得到本轮段文）
读出与 C7 完全一致（mem + 短窗 + 问句，原模型注意力）。mem 之间无递归（S 外生）→
无需截断 BPTT，逐读点独立反传。
训练 loss 与 H1 同源：同 teacher（teacher_train.pt top-64 重归一 KL）。
mode eval：val 上全词表精确 KL，R8 = (KL_C3′ − KL_C8)/KL_C3′，分桶同 H1（归因表用，不卡线）。
用法: c8_train.py --mode train --gpu 3 --epochs 2 --ckpt r2/runs/c8/ckpt_c8.pt
      c8_train.py --mode eval --gpu 3 --ckpt r2/runs/c8/ckpt_c8.pt --out r2/results/r_c8_val.json
"""
import argparse, json, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_train import (render, win_msgs, turn_seg_text, pair_msgs, load_dialogs, sampled_turns,
                      write_seg, read_kl, make_cache, BUCKETS)

ROOT = "/cache/zhangjing/samantha"
MP = "/cache/zhangjing/models/Qwen3-8B"
SDIM = 8 * 128 * 128


class SlotProj(nn.Module):
    """S [8,128,128] → 槽嵌入 [1, M, hidden]（R1 状态 → 写 token 嵌入）。"""

    def __init__(self, M=64, dim=4096, d=1024):
        super().__init__()
        self.M = M
        self.ln = nn.LayerNorm(SDIM)
        self.enc = nn.Linear(SDIM, d)
        self.code = nn.Parameter(torch.randn(M, d) * 0.02)   # 槽身份
        self.dec = nn.Linear(2 * d, dim)
        nn.init.normal_(self.dec.weight, std=1e-3)           # 起步 ≈ 嵌入尺度，code 有梯度
        nn.init.zeros_(self.dec.bias)

    def forward(self, S):   # S [8,128,128] fp32
        b = F.gelu(self.enc(self.ln(S.reshape(-1))))          # [d]
        e = torch.cat([self.code, b.unsqueeze(0).expand(self.M, -1)], -1)
        return self.dec(F.gelu(e)).unsqueeze(0)               # [1, M, dim]


def mem_c8(model, tok, d, t, P, S):
    """读出轮 t 的 mem：write(seg_{t-1}, P(S_{t-1}))，past=None（历史只在 S 里）。"""
    if t == 1:
        seg = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
    else:
        seg = torch.tensor([tok(turn_seg_text(tok, d, t - 1), add_special_tokens=False).input_ids],
                           device=model.device)
    wemb = P(S).to(torch.bfloat16)
    return write_seg(model, seg, wemb, ckpt=True)


def train_mode(a, model, tok, P, ds, train_ids, S):
    tc = torch.load(a.teacher, map_location="cpu")
    tmap = {(x["did"], x["turn"]): x for x in tc}
    print(f"teacher points: {len(tmap)}", flush=True)
    dialogs = [i for i in train_ids if any((i, t) in tmap for t in sampled_turns(ds[i]))]
    print(f"train dialogs with points: {len(dialogs)}", flush=True)
    opt = torch.optim.AdamW(P.parameters(), lr=a.lr, weight_decay=0.0)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        order = list(dialogs)
        random.Random(20261205 + ep).shuffle(order)
        pend, npend = [], 0
        tpt = time.time()
        for di, did in enumerate(order):
            d = ds[did]
            dpts = [t for t in sampled_turns(d) if (did, t) in tmap and t >= 2]
            for t in dpts:
                x = tmap[(did, t)]
                pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                  device=model.device)
                ri = torch.tensor([tok(d["turns"][t]["assistant"], add_special_tokens=False).input_ids],
                                  device=model.device)
                mk, mv = mem_c8(model, tok, d, t, P, S[(did, t - 1)].to(model.device).float())
                pend.append(read_kl(model, mk, mv, pi, ri, x["ids"].to(model.device),
                                    x["lp"].to(model.device).float(), ckpt=True))
                npend += 1
                if npend % 25 == 0:
                    print(f"ep{ep} dlg{di} pts {npend} {(time.time()-tpt)/25:.2f}s/pt", flush=True)
                    tpt = time.time()
                if len(pend) >= a.accum:
                    loss = torch.stack(pend).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(P.parameters(), 1.0)
                    opt.step()
                    step += 1
                    pend = []
                    if step % 50 == 0:
                        print(f"ep{ep} {di}/{len(order)} step{step} "
                              f"loss {float(loss):.4f} {(time.time()-t0)/60:.1f}min", flush=True)
                        t0 = time.time()
        if pend:
            loss = torch.stack(pend).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        torch.save(dict(P=P.state_dict(), M=P.M, meta="c8", step=step), a.ckpt)
        print(f"epoch {ep} done, ckpt saved {a.ckpt}", flush=True)


@torch.no_grad()
def eval_mode(a, model, tok, P, ds, val_ids, S):
    ck = torch.load(a.ckpt, map_location="cpu")
    P.load_state_dict(ck["P"])
    P.to(model.device).float().eval()
    recs = []
    t0 = time.time()
    for did in val_ids:
        d = ds[did]
        st = set(sampled_turns(d))
        for t in sorted(st):
            if t < 2 or (did, t - 1) not in S:
                continue
            ri = torch.tensor([tok(d["turns"][t]["assistant"], add_special_tokens=False).input_ids],
                              device=model.device)
            rlen = ri.shape[1]
            tmsgs = [{"role": "system", "content": d["system"]}] + pair_msgs(d, t)
            ti = torch.cat([torch.tensor([tok(render(tok, tmsgs), add_special_tokens=False).input_ids],
                                         device=model.device), ri], 1)
            t_lp = F.log_softmax(model(input_ids=ti, logits_to_keep=rlen + 1).logits[0, :rlen].float(), -1)
            c3 = torch.cat([torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                         device=model.device), ri], 1)
            c3_lp = F.log_softmax(model(input_ids=c3, logits_to_keep=rlen + 1).logits[0, :rlen].float(), -1)
            pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                              device=model.device)
            mk, mv = mem_c8(model, tok, d, t, P, S[(did, t - 1)].to(model.device).float())
            c = make_cache(model, mk, mv)
            o = model(input_ids=torch.cat([pi, ri], 1), past_key_values=c, logits_to_keep=rlen + 1)
            s_lp = F.log_softmax(o.logits[0, :rlen].float(), -1)
            kl3 = (t_lp.exp() * (t_lp - c3_lp)).sum(-1).mean().item()
            kl8 = (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean().item()
            recs.append(dict(did=did, turn=t, rlen=rlen, kl3=kl3, kl8=kl8))
        if len(recs) % 200 < 3:
            print(f"{len(recs)} points {(time.time()-t0)/60:.1f}min", flush=True)
    kl3 = sum(r["kl3"] for r in recs) / len(recs)
    kl8 = sum(r["kl8"] for r in recs) / len(recs)
    R = (kl3 - kl8) / kl3
    bk = {}
    for lo, hi in BUCKETS:
        rs = [r for r in recs if lo <= r["turn"] <= hi]
        if not rs:
            continue
        b3 = sum(r["kl3"] for r in rs) / len(rs)
        b8 = sum(r["kl8"] for r in rs) / len(rs)
        bk[f"{lo}-{hi if hi < 10**9 else '+'}"] = dict(n=len(rs), kl3=b3, kl8=b8, R=(b3 - b8) / b3)
    out = dict(created=time.strftime("%F %T"), ckpt=a.ckpt, cond="C8", n_points=len(recs),
               kl3=kl3, kl8=kl8, R=R, buckets=bk, per_point=recs,
               note="C8 辅臂归因读数（S 冻结、只训投影器），不进 H1 判据")
    p = a.out or f"{ROOT}/r2/results/r_c8_val.json"
    json.dump(out, open(p, "w"), ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_point"}, ensure_ascii=False, indent=1))
    print("written", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--data", default=f"{ROOT}/r2/data/v3_train.jsonl")
    ap.add_argument("--val", default=f"{ROOT}/r2/data/v3_val.jsonl")
    ap.add_argument("--teacher", default=f"{ROOT}/r2/runs/h1/teacher_train.pt")
    ap.add_argument("--states", default=f"{ROOT}/r2/runs/c8/state_S.pt")
    ap.add_argument("--ckpt", default=f"{ROOT}/r2/runs/c8/ckpt_c8.pt")
    ap.add_argument("--out", default="")
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    a = ap.parse_args()
    torch.manual_seed(20261205)
    split = json.load(open(f"{ROOT}/r2/data/split_v3.json"))
    ds = load_dialogs([a.data])
    train_ids = [i for i in split["train"] if i in ds]
    dsv = load_dialogs([a.val])
    val_ids = [i for i in split["val"] if i in dsv]
    SD = torch.load(a.states, map_location="cpu", weights_only=False)["S"]
    print(f"states: {len(SD)}", flush=True)
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": a.gpu}).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)      # 主模型全冻结（无 LoRA）
    P = SlotProj(a.M).to(a.gpu).float()
    print(f"proj params: {sum(p_.numel() for p_ in P.parameters())/1e6:.1f}M", flush=True)
    if a.mode == "train":
        train_mode(a, model, tok, P, ds, train_ids, SD)
    else:
        eval_mode(a, model, tok, P, dsv, val_ids, SD)


if __name__ == "__main__":
    main()
