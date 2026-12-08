"""Samantha G2 状态预计算：base 流式读「被截掉的 profile+历史」，存 GRU 输入序列。
被截上下文 = HEADER + 【背景资料】system + turns[:-1]（BS 短窗之外的全部；final_user 已在短窗内，不重复读）。
对每条对话：base 前向被截文本（no_grad），取注入层中间层（layers[len//2]）hidden，
每 POOL 个 token mean-pool 后 fp16 存盘（供 train_g2 在线 GRU）。
错配配对：按池化后序列长度分桶（±15%），固定 seed 随机配对，同桶内换（保证同长度分布）。
用法: python g2_state.py --base $M/Qwen2.5-7B --dialogs 'data/v2_*.jsonl' \
        --out results/r_qwen25_v2/g2state.pt --gpu 5
"""
import argparse, glob, json, random, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"
POOL = 8

def text_trunc(d):
    """被截上下文文本（BS 短窗之外的部分）。"""
    s = HEADER + "【背景资料】\n" + d["system"] + "\n\n"
    for t in d["turns"][:-1]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s

class CapHooks:
    def __init__(self, model, layer):
        self.h = None
        model.model.layers[layer].register_forward_hook(self._mk())
    def _mk(self):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.h = h[0].float()
        return hook

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--dialogs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                                 device_map={"": a.gpu}).eval()
    L = len(model.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    mid = layers[len(layers) // 2]
    hk = CapHooks(model, mid)
    D = sorted([json.loads(l) for f in sorted(glob.glob(a.dialogs)) for l in open(f)],
               key=lambda d: d["id"])
    if a.limit: D = D[:a.limit]
    print(f"read layer {mid}, {len(D)} dialogs, pool {POOL}", flush=True)
    out = {}
    t0 = time.time()
    for k, d in enumerate(D):
        ids = tok(text_trunc(d), add_special_tokens=True).input_ids
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=dev))
        h = hk.h.cpu()                       # [T, H]
        T = (h.shape[0] // POOL) * POOL
        pooled = h[:T].reshape(T // POOL, POOL, -1).mean(1).half()
        out[d["id"]] = pooled
        if k % 200 == 0:
            print(f"[g2state] {k}/{len(D)} {time.time() - t0:.0f}s "
                  f"rows={sum(v.shape[0] for v in out.values())}", flush=True)
    # ---- 错配配对（同长度桶 ±15%，固定 seed）----
    rng = random.Random(777)
    ids_sorted = sorted(out, key=lambda i: out[i].shape[0])
    pairs = {}
    i = 0
    while i < len(ids_sorted):
        j = i
        while j < len(ids_sorted) and out[ids_sorted[j]].shape[0] <= out[ids_sorted[i]].shape[0] * 1.15:
            j += 1
        bucket = ids_sorted[i:j]
        if len(bucket) >= 2:
            b = bucket[:]; rng.shuffle(b)
            for x, y in zip(b, b[1:] + b[:1]):  # 循环轮换：桶内人人有错配对象
                pairs[x] = y
        i = j
    torch.save(dict(state=out, pairs=pairs, mid=mid, pool=POOL), a.out)
    print(f"saved {len(out)} dialogs, {len(pairs)} mismatch pairs -> {a.out}", flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
