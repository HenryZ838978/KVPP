"""P2 诊断（R11）：C2 生成崩坏的归因对照。
模式：
  inj  = base+短窗+router 注入（复刻 p2_gen.py C2 路径，抽 20 条）
  noinj= base+短窗、零注入（唯一差别 = 不挂 TrainHooks / S 置零读出）
  以及对已有 gen.jsonl 的长度分布统计（C2 vs C0，judge 长度偏差证据）。
归因逻辑：若 noinj 同样循环/带垃圾尾巴 → base 底座+短窗前缀的解码问题（与 router 无关）；
若仅 inj 循环 → 注入链路 bug（R11 第 2/3 条方向）。
"""
import argparse, glob, json, os, sys
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_g2v2 import Bottleneck, DeltaWrite, ReadProj, TrainHooks, prefix_ids_bs

M = "/cache/zhangjing/models"
f = dict(base=f"{M}/Qwen2.5-7B", g2="runs/g2v3_qwen25_ftest_clean", g1="runs/g1_train_ft")
HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"

def text_trunc_k(d, k):
    s = HEADER + "【背景资料】\n" + d["system"] + "\n\n"
    for t in d["turns"][:k]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--gpu", type=int, default=2)
a = ap.parse_args()
dev = f"cuda:{a.gpu}"

tok = AutoTokenizer.from_pretrained(f["base"])
base = AutoModelForCausalLM.from_pretrained(f["base"], dtype=torch.bfloat16,
                                            device_map={"": a.gpu}).eval()
L = len(base.model.layers)
layers = sorted(set(range(1, L - 2, 4)))
dim = base.config.hidden_size
hist_layers = [L // 2, 3 * L // 4]

ck = torch.load(f"{f['g2']}/nets.pt", map_location="cpu")
dw = DeltaWrite(2 * dim, 8, 128, 128, decay="none"); dw.load_state_dict(ck["dw"]); dw.to(dev).float().eval()
rp = nn.ModuleList([ReadProj(dim, 8, 128, 128) for _ in layers]); rp.load_state_dict(ck["rp"]); rp.to(dev).float().eval()
fnet = nn.ModuleList([Bottleneck(dim, 256) for _ in layers])
fnet.load_state_dict(torch.load(f"{f['g1']}/nets_best.pt", map_location="cpu")); fnet.to(dev).float().eval()
nets = {l: (lambda h, S, i=i: fnet[i](h) + rp[i](h, S)) for i, l in enumerate(layers)}
hooks = TrainHooks(base, nets)
buf = {ly: [] for ly in hist_layers}
for ly in hist_layers:
    base.model.layers[ly].register_forward_hook(
        (lambda b: lambda mod, inp, out: b.append(out[0] if isinstance(out, tuple) else out))(buf[ly]))

ft = set(json.load(open("results/r_qwen25_v2/final_test_ids.json"))["ids"])
D = [json.loads(l) for f_ in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f_)]
D = [d for d in D if d["id"] in ft]
import random; random.seed(7)
pts = [(d, 10) for d in random.sample([d for d in D if len(d["turns"]) >= 11], a.n)]

def gen(pfx_ids, S, max_new=96):
    """S=None → 完全不注入（纯 base+短窗）；S=tensor → C2 注入路径。"""
    p = len(pfx_ids)
    if S is not None:
        hooks.S = S
        hooks.sl = slice(p - 1, p)
    with torch.no_grad():
        po = base(input_ids=torch.tensor([pfx_ids], device=dev), use_cache=True)
        g = [int(po.logits[0, -1].argmax())]
        if S is not None:
            hooks.sl = slice(0, 1)
        nl = tok("\n").input_ids[-1]
        for _ in range(max_new - 1):
            out = base(input_ids=torch.tensor([[g[-1]]], device=dev),
                       past_key_values=po.past_key_values, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
            if nxt == tok.eos_token_id or (nxt == nl and g[-1] == nl): break
            g.append(nxt)
    hooks.sl = None; hooks.S = None
    return tok.decode(g, skip_special_tokens=True)

out = []
for d, k in pts:
    with torch.no_grad():
        for b in buf.values(): b.clear()
        base(input_ids=torch.tensor([tok(text_trunc_k(d, k), add_special_tokens=True).input_ids], device=dev))
        h = torch.cat([b[0][0] for b in buf.values()], -1)
        S = dw(h.float())
    g = dict(id=d["id"], k=k, system=d["system"], turns=d["turns"][:k],
             final_user=d["turns"][k]["user"])
    pfx = prefix_ids_bs(tok, g)
    out.append(dict(id=d["id"], inj=gen(pfx, S), noinj=gen(pfx, None)))
    print(f"id={d['id']} done", flush=True)

json.dump(out, open("runs/p2/diag_inj_vs_noinj.json", "w"), indent=1, ensure_ascii=False)

# 重复度量化：生成文本后半是否为某 2-gram 的循环
def rep_score(t):
    if len(t) < 12: return 0.0
    tail = t[len(t)//2:]
    for n in (2, 3, 4, 5, 6):
        grams = [tail[i:i+n] for i in range(len(tail) - n)]
        if grams and len(set(grams)) / len(grams) < 0.5:
            return len(set(grams)) / len(grams)
    return 1.0
si = sum(1 for x in out if rep_score(x["inj"]) < 1.0) / len(out)
sn = sum(1 for x in out if rep_score(x["noinj"]) < 1.0) / len(out)
li = sum(len(x["inj"]) for x in out) / len(out); ln = sum(len(x["noinj"]) for x in out) / len(out)
print(f"\n重复循环率: inj {si:.0%}  noinj {sn:.0%}   平均长度: inj {li:.0f}  noinj {ln:.0f}")
