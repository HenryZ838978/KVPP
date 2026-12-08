"""Q6-A 前置：干净 G1（G1@2408，未见过 final_test）在 final_test 上的逐对话 KL。

与 train_g1.py eval_full / train_g2v2.py 的 g1 条件完全同口径：
整段全前向、sl 含前缀末位（p-1 起）、全词表 KL(IF‖student)、同一 prompt 构造。
输出 rows json（id/kl/t1），probe/turns 从 G2 的 eval_rows.json 合并，
然后生成 eval_rows_g1clean.json（g1 行替换为干净版）供 bootstrap_gate.py 用。
用法: python eval_g1_clean.py --g1 runs/g1_train_ft/nets_best.pt \
        --rows runs/g2v3_qwen25_ftest/eval_rows.json \
        --data results/r_qwen25_v2 --out runs/g1_train_ft
"""
import argparse, glob, json, os
import torch, torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"

def msgs_inst(d, full):
    turns = d["turns"] if full else d["turns"][-1:]
    m = [{"role": "system", "content": d["system"]}] if full else []
    for t in turns:
        m += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
    return m + [{"role": "user", "content": d["final_user"]}]

def text_base(d):
    s = HEADER
    for t in d["turns"][-1:]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s + f"用户：{d['final_user']}\nSamantha："

def prefix_ids_bs(tok, d):
    return tok(text_base(d), add_special_tokens=True).input_ids

def prefix_ids_i(tok, d):
    txt = tok.apply_chat_template(msgs_inst(d, True), add_generation_prompt=True, tokenize=False,
                                  enable_thinking=False)
    return tok(txt, add_special_tokens=False).input_ids

class Bottleneck(nn.Module):
    def __init__(self, dim, rank, hidden=1024):
        super().__init__()
        self.up = nn.Linear(dim, hidden); self.mid = nn.Linear(hidden, rank); self.dn = nn.Linear(rank, dim)

    def forward(self, h):
        return self.dn(F.gelu(self.mid(F.gelu(self.up(h)))))

class Hooks:
    def __init__(self, model, nets):
        self.nets = nets; self.inj_layers = set(nets); self.sl = None
        self.hs = [ly.register_forward_hook(self._mk(i)) for i, ly in enumerate(model.model.layers)]

    def _mk(self, i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if i in self.inj_layers and self.sl is not None:
                h = h.clone()
                x = h[0, self.sl]
                h[0, self.sl] = (x + self.nets[i](x.float())).to(h.dtype)
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h
        return hook

    def clear(self):
        for h in self.hs: h.remove()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", required=True); ap.add_argument("--rows", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="/cache/zhangjing/models/Qwen2.5-7B")
    ap.add_argument("--inst", default="/cache/zhangjing/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--gpu_i", type=int, default=1)
    a = ap.parse_args()
    dev, dev_i = f"cuda:{a.gpu}", f"cuda:{a.gpu_i}"

    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                                device_map={"": a.gpu}).eval()
    tok_i = AutoTokenizer.from_pretrained(a.inst)
    mi = AutoModelForCausalLM.from_pretrained(a.inst, dtype=torch.bfloat16,
                                              device_map={"": a.gpu_i}).eval()
    L = len(base.model.layers)
    layers = sorted(set(range(1, L - 2, 4)))
    lmap = {l: i for i, l in enumerate(layers)}
    nets = nn.ModuleList([Bottleneck(base.config.hidden_size, a.rank) for _ in layers])
    nets.load_state_dict(torch.load(a.g1, map_location="cpu"))
    nets.to(dev).float().eval()
    hooks = Hooks(base, {l: nets[lmap[l]] for l in layers})

    R = json.load(open(a.rows))
    g1_rows = [r for r in R if r["cond"] == "g1"]
    order = [r["id"] for r in g1_rows]                      # 与 G2 eval 完全同对话同顺序
    D = {d["id"]: d for d in [json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl"))
                              for l in open(f)]}
    T = {t["id"]: t["resp"] for t in json.load(open(f"{a.data}/teacher.json"))}

    out_rows = []
    with torch.no_grad():
        for did in order:
            d = D[did]; r = T[did]; n = len(r)
            pI = prefix_ids_i(tok_i, d)
            lpIF = F.log_softmax(mi(input_ids=torch.tensor([pI + r], device=dev_i))
                                 .logits[0, len(pI) - 1:len(pI) - 1 + n].float(), -1)
            pfx = prefix_ids_bs(tok, d); p = len(pfx); ids = pfx + r
            hooks.sl = slice(p - 1, p - 1 + n)
            lp = F.log_softmax(base(input_ids=torch.tensor([ids], device=dev))
                               .logits[0, p - 1:p - 1 + n].float(), -1)
            lpIF, lp = lpIF.to(dev), lp.to(dev)
            out_rows.append(dict(id=did,
                                 kl=(lpIF.exp() * (lpIF - lp)).sum(-1).mean().item(),
                                 t1=(lpIF.argmax(-1) == lp.argmax(-1)).float().mean().item()))
    hooks.clear()
    json.dump(out_rows, open(f"{a.out}/g1_clean_rows.json", "w"))
    print(f"clean G1 rows: {len(out_rows)}  mean KL {sum(r['kl'] for r in out_rows) / len(out_rows):.4f}")

    # 生成 g1 行替换后的 eval_rows（probe/turns 从原 g1 行取）
    clean = {r["id"]: r for r in out_rows}
    meta = {r["id"]: (r["probe"], r["turns"]) for r in g1_rows}
    R2 = []
    for r in R:
        if r["cond"] == "g1":
            pr, tu = meta[r["id"]]
            R2.append(dict(cond="g1", id=r["id"], probe=pr, turns=tu,
                           kl=clean[r["id"]]["kl"], t1=clean[r["id"]]["t1"]))
        else:
            R2.append(r)
    json.dump(R2, open(f"{a.out}/eval_rows_g1clean.json", "w"))
    print(f"swapped eval_rows -> {a.out}/eval_rows_g1clean.json")

if __name__ == "__main__":
    main()
