"""Samantha G2 v2 逐 token 权重（顾问 R2 第 5 条）：
w_t = 1 + α·KL_t(IF‖IS)——「这个 reply token 依赖被截历史的程度」，离线算一次。
IF 分布用 g1collect 的 top-64（tvals/tidx）；IS = Instruct 只喂最后一轮（无历史），
全词表 log_softmax。KL 用 top-64 主部 + 双侧尾部近似。
输出 results/<data>/is_kl.pt: {id: [n_reply] float32}
用法: python is_weights.py --inst $M/Qwen2.5-7B-Instruct --data results/r_qwen25_v2 --gpu 1
"""
import argparse, glob, json, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def msgs_inst(d, full):
    turns = d["turns"] if full else d["turns"][-1:]
    m = [{"role": "system", "content": d["system"]}] if full else []
    for t in turns:
        m += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
    return m + [{"role": "user", "content": d["final_user"]}]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--q3", type=int, default=0)   # Qwen3：enable_thinking=False（g1_data_q3 同口径）
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    tpl_kw = dict(enable_thinking=False) if a.q3 else {}
    tok = AutoTokenizer.from_pretrained(a.inst)
    m = AutoModelForCausalLM.from_pretrained(a.inst, dtype=torch.bfloat16,
                                             device_map={"": a.gpu}).eval()
    C = torch.load(f"{a.data}/g1collect.pt", map_location="cpu")
    meta, tvals, tidx = C["meta"], C["tvals"], C["tidx"]
    segs, ids_in_order, start = [], [], 0
    for row in meta.tolist():
        if not ids_in_order or ids_in_order[-1] != row[0]:
            ids_in_order.append(row[0]); segs.append([start, None])
        start += 1
    for i in range(1, len(segs)): segs[i - 1][1] = segs[i][0]
    segs[-1][1] = len(meta)
    seg_of = {ids_in_order[i]: segs[i] for i in range(len(ids_in_order))}

    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.data}/teacher.json"))}
    D = [json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)]
    out = {}; t0 = time.time()
    for i, d in enumerate(D):
        if d["id"] not in seg_of or d["id"] not in T: continue
        r = T[d["id"]]; n = len(r)
        txt = tok.apply_chat_template(msgs_inst(d, False), add_generation_prompt=True,
                                      tokenize=False, **tpl_kw)
        pI = tok(txt, add_special_tokens=False).input_ids
        with torch.no_grad():
            lp = F.log_softmax(m(input_ids=torch.tensor([pI + r], device=dev))
                               .logits[0, len(pI) - 1:len(pI) - 1 + n].float(), -1)
        s, e = seg_of[d["id"]]
        tv, ti = tvals[s:e].to(dev), tidx[s:e].to(dev)      # IF top-64（log 值）
        ls = lp.gather(-1, ti)                               # IS 在 top-64 上的 log
        main = (tv.exp() * (tv - ls)).sum(-1)
        p_t, p_i = tv.exp().sum(-1), ls.exp().sum(-1)         # 尾部近似
        tail = (1 - p_t).clamp(min=1e-6) * ((1 - p_t).clamp(min=1e-6).log()
                                            - (1 - p_i).clamp(min=1e-6).log())
        out[d["id"]] = (main + tail).cpu().to(torch.float32)
        if (i + 1) % 400 == 0:
            print(f"{i+1}/{len(D)} {(time.time()-t0)/60:.1f}min", flush=True)
    torch.save(out, f"{a.data}/is_kl.pt")
    v = torch.cat([x for x in out.values()])
    print(f"DONE {len(out)} rows; KL(IF||IS) mean={v.mean():.3f} p90={v.quantile(0.9):.3f} "
          f"max={v.max():.3f}", flush=True)

if __name__ == "__main__":
    main()
