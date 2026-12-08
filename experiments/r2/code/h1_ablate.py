"""H1 消融（R19-2，B 波替代 r32；val 选型期读数，不碰 test_v3）。

在标准 C7 评测（teacher / C3′ / C7 三前向）的基础上加两个消融读数：
  (i)  nowin   无短窗：C7 读出去掉上一轮原文，prompt 只剩本轮问句——测 R 里有多少来自槽、
              多少来自短窗原文。R_nw = (KL_C3′ − KL_C7_nw)/KL_C3′。
  (ii) mismatch 错配 mem：读出用**上一条对话**（sorted 顺序的前一个 did）的 mem（最近轮 s≤t）
              ——若 R 不降，说明槽内容没被用上（R1 护栏 b 同款）。R_mm 同式。
teacher/C3′/mem 链只算一次，三个读数同点配对。用法：
  h1_ablate.py --ckpt r2/runs/h1/ckpt_M64_r16_k8.pt --gpu 4 --out r2/results/r_h1_ablate.json
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_train import (LoRALinear, install_lora, make_cache, write_seg, render, win_msgs,
                      turn_seg_text, pair_msgs, load_dialogs, sampled_turns, BUCKETS)

ROOT = "/cache/zhangjing/samantha"
MP = "/cache/zhangjing/models/Qwen3-8B"


def agg(recs, key):
    if not recs:
        return None
    kl3 = sum(r["kl3"] for r in recs) / len(recs)
    klx = sum(r[key] for r in recs) / len(recs)
    out = dict(kl3=kl3, klx=klx, R=(kl3 - klx) / kl3, n=len(recs))
    bk = {}
    for lo, hi in BUCKETS:
        rs = [r for r in recs if lo <= r["turn"] <= hi]
        if not rs:
            continue
        b3 = sum(r["kl3"] for r in rs) / len(rs)
        bx = sum(r[key] for r in rs) / len(rs)
        bk[f"{lo}-{hi if hi < 10**9 else '+'}"] = dict(n=len(rs), R=(b3 - bx) / b3)
    out["buckets"] = bk
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=f"{ROOT}/r2/data/v3_val.jsonl")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--out", default=f"{ROOT}/r2/results/r_h1_ablate.json")
    ap.add_argument("--frozen", action="store_true",
                    help="B0 模式（R24-2 护栏）：profile 单段写入后冻结，不逐轮重写；"
                         "mismatch = 换上一条对话的 mem_0（同样只写一段）")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": a.gpu}).eval()
    ck = torch.load(a.ckpt, map_location="cpu")
    install_lora(model, ck["lora_r"])
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data.copy_(ck["lora"][n].to(p.dtype))
    M, mp = ck["M"], ck.get("mp", 0)
    wemb = ck["wtok"].to(a.gpu).to(torch.bfloat16).unsqueeze(0)
    print(f"ckpt M={M} mp={mp} lora_r={ck['lora_r']}", flush=True)

    split = json.load(open(f"{ROOT}/r2/data/split_v3.json"))
    ds = load_dialogs([a.data])
    val_ids = [i for i in split["val"] if i in ds]

    recs, prev_snaps = [], None   # prev_snaps: {turn: (mk, mv)} 上一条对话全轮 mem 快照
    t0 = time.time()
    for did in sorted(val_ids):
        d = ds[did]
        LoRALinear.enabled = True
        sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
        mem_k, mem_v = write_seg(model, sys_ids, wemb)
        LoRALinear.enabled = False
        snaps = {}
        st = set(sampled_turns(d))
        for t in range(len(d["turns"])):
            if t in st:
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
                kl3 = (t_lp.exp() * (t_lp - c3_lp)).sum(-1).mean().item()

                def read_lp(past_k, past_v, prompt):
                    c = make_cache(model, past_k, past_v)
                    o = model(input_ids=torch.cat([prompt, ri], 1), past_key_values=c,
                              logits_to_keep=rlen + 1)
                    return F.log_softmax(o.logits[0, :rlen].float(), -1)

                # (0) normal：mem + 短窗（B0 护栏需要自身的正常读数算比值；C7 模式下与官方 R 同口径）
                pi_n = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                   device=model.device)
                n_lp = read_lp(mem_k, mem_v, pi_n)
                kl_n = (t_lp.exp() * (t_lp - n_lp)).sum(-1).mean().item()

                # (i) nowin：只有本轮问句（去掉上一轮原文）
                q = d["turns"][t]["user"]
                qi = torch.tensor([tok(render(tok, [{"role": "user", "content": q}]),
                                        add_special_tokens=False).input_ids], device=model.device)
                nw_lp = read_lp(mem_k, mem_v, qi)
                kl_nw = (t_lp.exp() * (t_lp - nw_lp)).sum(-1).mean().item()

                # (ii) mismatch：上一条对话的 mem（最近轮 s ≤ t；首条对话无 partner，跳过）
                #   mp>0（B 变体，R23-4 护栏）：只换**增量槽 Mr**（位置 mp..M-1），Mp 保留本对话
                #   profile——若 mid 类提升扛不住这个错配，B 的增量槽就没有可验证的内容。
                kl_mm = None
                if prev_snaps:
                    s = max([x for x in prev_snaps if x <= t], default=None)
                    if s is not None:
                        mk, mv = prev_snaps[s]
                        if mp:
                            mk = torch.cat([mem_k[:, :, :, :mp], mk[:, :, :, mp:]], 3)
                            mv = torch.cat([mem_v[:, :, :, :mp], mv[:, :, :, mp:]], 3)
                        pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                          device=model.device)
                        mm_lp = read_lp(mk, mv, pi)
                        kl_mm = (t_lp.exp() * (t_lp - mm_lp)).sum(-1).mean().item()

                recs.append(dict(did=did, turn=t, rlen=rlen, kl3=kl3, kl_n=kl_n, kl_nw=kl_nw, kl_mm=kl_mm))
            if not a.frozen:
                seg = torch.tensor([tok(turn_seg_text(tok, d, t), add_special_tokens=False).input_ids],
                                   device=model.device)
                mem_k, mem_v = write_seg(model, seg, wemb[:, mp:] if mp else wemb, mem_k, mem_v, mp=mp)
                LoRALinear.enabled = False
            snaps[t] = (mem_k, mem_v)   # 写完 t 轮后的 mem（读 t+1 时用；B0 模式下恒为 mem_0）
        prev_snaps = snaps
        if len(recs) % 200 < 3:
            print(f"{len(recs)} points {(time.time()-t0)/60:.1f}min", flush=True)

    mrows = [r for r in recs if r["kl_mm"] is not None]
    out = dict(created=time.strftime("%F %T"), ckpt=a.ckpt, M=M, mp=mp,
               normal=agg(recs, "kl_n"),
               nowin=agg(recs, "kl_nw"), mismatch=agg(mrows, "kl_mm"), n_points=len(recs),
               n_mismatch=len(mrows),
               note="R19-2 B 波消融：normal=mem+短窗；nowin=去掉短窗只留 mem；mismatch=用上一条对话的 mem"
                    "（frozen 模式下=换上一条对话的 mem_0）")
    json.dump(out, open(a.out, "w"), ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_point"}, ensure_ascii=False, indent=1))
    print("written", a.out)


if __name__ == "__main__":
    main()
