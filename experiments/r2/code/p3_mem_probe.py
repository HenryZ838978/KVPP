"""P3 显存增长定位（R21-3）：C7 循环 200 轮，逐 20 轮记录
  mem_alloc = torch.cuda.memory_allocated（当前活张量）
  mem_peak  = torch.cuda.max_memory_allocated（峰值）
若 alloc 平而 peak 爬升 ⇒ 分配器峰值/碎片伪影（真实 KV 常数，主张成立）；
若 alloc 也线性涨 ⇒ 有泄漏（本轮 token KV 未释放 / cache 累积），必须修。GPU5，~10 分钟。
"""
import glob, json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
from p3_latency import make_cache, render, win_msgs, turn_seg_text, write_seg, msgs_turns

MP = "/cache/zhangjing/models/Qwen3-8B"
ROOT = "/cache/zhangjing/samantha"
dev = 5

tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": dev}).eval()
D = [json.loads(l) for f_ in sorted(glob.glob(f"{ROOT}/r2/data/v3_long_s*.jsonl")) for l in open(f_)]
D = [d for d in D if len(d["turns"]) >= 30]
big = dict(id=D[0]["id"], system=D[0]["system"], turns=[])
for d in D:
    big["turns"] += d["turns"]
    if len(big["turns"]) >= 220:
        break
M = 64
wtok = torch.randn(M, 4096, device=dev, dtype=torch.bfloat16) * 0.01
wemb = wtok.unsqueeze(0)
N = 200

with torch.no_grad():
    sys_ids = torch.tensor([tok(big["system"], add_special_tokens=True).input_ids], device=dev)
    mem_k, mem_v = write_seg(model, sys_ids, wemb)
    for t in range(1, N + 1):
        pi = torch.tensor([tok(render(tok, win_msgs(big, t)), add_special_tokens=False).input_ids], device=dev)
        c = make_cache(model, mem_k, mem_v)
        o = model(input_ids=pi, past_key_values=c, logits_to_keep=1, use_cache=True)
        del o, c
        seg = torch.tensor([tok(turn_seg_text(tok, big, t - 1), add_special_tokens=False).input_ids], device=dev)
        mem_k, mem_v = write_seg(model, seg, wemb, mem_k, mem_v)
        del seg
        if t % 20 == 0:
            print(f"t={t:3d} alloc={torch.cuda.memory_allocated(dev)/2**30:.2f}G "
                  f"peak={torch.cuda.max_memory_allocated(dev)/2**30:.2f}G "
                  f"memk_norm={float(mem_k.float().abs().mean()):.4f}", flush=True)
print("PROBE_DONE")
