"""H5 · 判据 5「不漂」（GOAL_R5 §3.5，沿用 R3/R4 h3_drift/h4_drift 规则化口径）：正常轮循环率 / think 泄漏 / 长度。

R5 移植自 r4/code/h4_drift.py（口径零改动）：条件 B0 / C0 / Rtxt / **Rsum（新）**。
正常轮 = 非探针、非 mid/update 事实轮、t≥5（R2 normal_points 同口径），每对话按深度分层
抽 ≤3 个（d5–20 / d21–50 / d50+ 各 1）。Rsum 用与 v1_eval_r5 相同的压缩器（sump/lim）。
循环率 = rep_score(g) < 1.0（R1/R2 同款 n-gram 口径）；think 泄漏 = "<think" 子串；
长度 = 生成字符数。判据线：循环率 ≤ C0 + 2pp、think = 0、长度同档。

用法: $PY -I r5/code/h5_drift.py --gpu 0 --data r4/data/val_r4_all.jsonl --out r5/results/r_h5_drift_val.json
"""
import argparse, json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_train import (LoRALinear, install_lora, make_cache, write_seg, render, win_msgs)
from h2_eval import greedy, rep_score, prefix_msgs
from v1_eval_r5 import (Retriever, build_index, retrieve, pair_of, compress, sum_ref_msg,
                        MP, CKPT, ROOT)


def normal_points(d, per_dialog=3):
    """非探针、非 mid/update 事实轮，t≥5；按深度分层各抽 1。"""
    pt = {p["turn"] for p in d["probes"]}
    st = {f["turn"] for f in d["facts"] if f["cls"] in ("mid", "update")}
    cand = [t for t in range(5, len(d["turns"])) if t not in pt and t not in st]
    layers = ([t for t in cand if t <= 20], [t for t in cand if 20 < t <= 50],
              [t for t in cand if t > 50])
    return [ls[len(ls) // 2] for ls in layers if ls][:per_dialog]   # 层内取中位深度


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data", required=True)
    ap.add_argument("--conds", default="B0,C0,Rtxt")
    ap.add_argument("--K", type=int, default=50)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lim", type=int, default=80)
    ap.add_argument("--sump", default="v1", choices=["v1", "v2", "v2lit"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = a.gpu
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": dev}).eval()
    ck = torch.load(CKPT, map_location="cpu")
    install_lora(model, ck["lora_r"])
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data.copy_(ck["lora"][n].to(p.dtype))
    wemb = torch.nn.Parameter(ck["wtok"]).to(model.device).to(torch.bfloat16).unsqueeze(0)
    print(f"h0 ckpt loaded M={ck['M']}", flush=True)
    rt = None   # 惰性加载（C0 不需要，省 ~3GB 常驻）

    ds = {}
    for line in open(a.data):
        d = json.loads(line)
        ds[d["id"]] = d
    normals = [(did, t) for did in sorted(ds) for t in normal_points(ds[did])]
    print(f"dialogs {len(ds)} normals {len(normals)} conds {a.conds}", flush=True)

    res = dict(conds={}, n_normals=len(normals), K=a.K, k=a.k, lim=a.lim, sump=a.sump,
               created=time.strftime("%F %T"))
    for cond in a.conds.split(","):
        t0 = time.time()
        rows = []
        for i, (did, t) in enumerate(normals):
            d = ds[did]
            user_txt = d["turns"][t]["user"]
            if cond == "C0":
                msgs = prefix_msgs(d, t, user_txt)
                past = None
            else:
                sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids],
                                       device=model.device)
                mem_k, mem_v = write_seg(model, sys_ids, wemb)
                if cond == "B0":
                    msgs = win_msgs(d, t)
                elif cond == "Rtxt":
                    if rt is None:
                        rt = Retriever(dev)
                    texts, turns, embs = build_index(rt, tok, d, up_to=t - 1)
                    hits = retrieve(rt, user_txt, texts, turns, embs, a.K, a.k)
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + [m for turn, _ in hits for m in pair_of(d, turn)] + [wm[-1]]
                elif cond == "Rsum":
                    if rt is None:
                        rt = Retriever(dev)
                    texts, turns, embs = build_index(rt, tok, d, up_to=t - 1)
                    hits = retrieve(rt, user_txt, texts, turns, embs, a.K, a.k)
                    summ, _, _ = compress(model, tok, user_txt, hits, a.lim, a.sump) if hits else ("", 0, 0)
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + sum_ref_msg(summ) + [wm[-1]]
                else:
                    raise ValueError(cond)
                past = make_cache(model, mem_k, mem_v)
            g = greedy(model, tok, torch.tensor(
                [tok(render(tok, msgs), add_special_tokens=False).input_ids], device=model.device),
                past=past)
            rows.append(dict(did=did, turn=t, gen=g, loop=int(rep_score(g) < 1.0),
                             think=int("<think" in g), nchars=len(g)))
            torch.cuda.empty_cache()
            if i % 100 == 0:
                print(f"{cond} {i}/{len(normals)} loop {sum(r['loop'] for r in rows) / max(1, i + 1):.3f} "
                      f"{(time.time() - t0) / 60:.1f}min", flush=True)
        n = len(rows)
        res["conds"][cond] = dict(
            loop_rate=sum(r["loop"] for r in rows) / n,
            think_hits=sum(r["think"] for r in rows),
            mean_nchars=sum(r["nchars"] for r in rows) / n,
            n=n, rows=rows)
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)   # 逐条件落盘（防 OOM 丢数据）
        print(f"{cond}: loop {res['conds'][cond]['loop_rate']:.4f} "
              f"think {res['conds'][cond]['think_hits']} "
              f"len {res['conds'][cond]['mean_nchars']:.1f} ({(time.time() - t0) / 60:.1f}min)",
              flush=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("DONE ->", a.out, flush=True)


if __name__ == "__main__":
    main()
