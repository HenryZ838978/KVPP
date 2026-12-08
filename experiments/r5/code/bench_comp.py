"""P5 前置 · 压缩前向三拆微基准（R49 裁定一）：prefill / decode / 其余（tokenize+模板）。

复现 v1 lim80 的 compress() 调用形态（SUM_SYS v1 + 5 轮原文 + probe 问句，greedy max_new=80），
20 次取中位/p90，落 r5/results/p5_comp_breakdown.json。不进判据、不动任何评测集——
只回答：1902ms 里几成是逐 token decode（不可消的生成式开销）、几成是 prefill、几成是 Python 开销。
用法: $PY -I r5/code/bench_comp.py --gpu 0
"""
import argparse, json, statistics, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = "/cache/zhangjing/samantha"
MP = "/cache/zhangjing/models/Qwen3-8B"
N_REP = 20
SUM_SYS = ("你是通话记录压缩器。把给定的通话记录压缩成一段简短摘要，只保留与当前问题可能相关的事实"
           "（人物、时间、数值、偏好、改口或更新），丢掉寒暄和无关内容。直接输出摘要正文，不要解释、不要标题。")


def make_prompt(tok, d, t):
    """取 t-6..t-2 五轮（排除短窗）+ probe 问句，复现 compress() 的输入形态。"""
    hits = []
    for tt in range(t - 6, t - 1):
        tr = d["turns"][tt]
        hits.append(f"用户：{tr['user']}\nSamantha：{tr['assistant']}")
    q = next(p["question"] for p in d["probes"] if p["turn"] == t)
    lines = "\n".join(f"- {tx}" for tx in hits)
    msgs = [{"role": "system", "content": SUM_SYS},
            {"role": "user", "content": f"【当前问题】{q}\n【通话记录】\n{lines}"}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                   enable_thinking=False)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": a.gpu}).eval()
    d = json.loads(open(f"{ROOT}/r4/data/val_r4_long.jsonl").readline())
    t = next(p["turn"] for p in d["probes"] if p["turn"] >= 6)

    rows = []
    for rep in range(N_REP):
        t0 = time.perf_counter()
        txt = make_prompt(tok, d, t)
        ids = torch.tensor([tok(txt, add_special_tokens=False).input_ids], device=model.device)
        t1 = time.perf_counter()
        o = model(input_ids=ids, use_cache=True)          # 纯 prefill
        t2 = time.perf_counter()
        cache, n_dec = o.past_key_values, 0
        cur = ids
        for _ in range(80):                                # greedy decode（与 h2_eval.greedy 同法）
            nxt = int(o.logits[0, -1].argmax())
            n_dec += 1
            if nxt == tok.eos_token_id:
                break
            cur = torch.tensor([[nxt]], device=model.device)
            o = model(input_ids=cur, past_key_values=cache, use_cache=True)
        t3 = time.perf_counter()
        rows.append(dict(tok_ms=(t1 - t0) * 1000, prefill_ms=(t2 - t1) * 1000,
                         decode_ms=(t3 - t2) * 1000, total_ms=(t3 - t0) * 1000,
                         n_prompt=ids.shape[1], n_decoded=n_dec))
        print(f"rep {rep}: tok {rows[-1]['tok_ms']:.1f} prefill {rows[-1]['prefill_ms']:.1f} "
              f"decode {rows[-1]['decode_ms']:.1f} (n_dec={n_dec})", flush=True)

    def med(key):
        return statistics.median(r[key] for r in rows)

    out = dict(created=time.strftime("%F %T"), n_rep=N_REP, lim=80, sump="v1",
               n_prompt_tokens=rows[0]["n_prompt"], n_decoded_median=statistics.median(r["n_decoded"] for r in rows),
               med_ms={k: round(med(k), 1) for k in ("tok_ms", "prefill_ms", "decode_ms", "total_ms")},
               p90_ms={k: round(sorted(r[k] for r in rows)[int(N_REP * 0.9)], 1)
                      for k in ("prefill_ms", "decode_ms", "total_ms")},
               note="R49 裁定一微基准：不进判据；复现 v1 lim80 compress() 形态（val_r4_long 首对话 5 轮+probe）")
    json.dump(out, open(f"{ROOT}/r5/results/p5_comp_breakdown.json", "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
