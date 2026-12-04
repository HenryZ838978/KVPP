"""Samantha G2 v2 状态特征（顾问 R2）：被截上下文逐 token hidden，不池化。
写入端特征 = base 在层 14、21（L/2、3L/4，L=28）的 decoder 输出逐 token 拼接，
fp16 存 state2[id] = [T, 7168]。错配 pairs 从旧 g2state.pt 原样复制（同 seed 777 对照）。
用途：train_g2v2.py 里投影 k/v + gated delta rule 写入矩阵状态 S。
用法: python g2_state2.py --base $M/Qwen2.5-7B --data results/r_qwen25_v2 --gpu 0
"""
import argparse, glob, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"

def text_trunc(d):
    s = HEADER + "【背景资料】\n" + d["system"] + "\n\n"
    for t in d["turns"][:-1]:
        s += f"用户：{t['user']}\nSamantha：{t['assistant']}\n"
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                             device_map={"": a.gpu}).eval()
    L = len(m.model.layers)
    layers = [L // 2, 3 * L // 4]          # Qwen2.5-7B: [14, 21]
    buf = {}
    for ly in layers:
        buf[ly] = []
        m.model.layers[ly].register_forward_hook(
            (lambda b: lambda mod, inp, out: b.append(out[0] if isinstance(out, tuple) else out))(buf[ly]))

    D = [json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)]
    state2 = {}
    t0 = time.time(); ntok = 0
    for i, d in enumerate(D):
        ids = tok(text_trunc(d), add_special_tokens=True).input_ids
        for b in buf.values(): b.clear()
        with torch.no_grad():
            m(input_ids=torch.tensor([ids], device=dev))
        h = torch.cat([b[0][0] for b in buf.values()], -1)  # [T, 7168]，不池化
        state2[d["id"]] = h.to(torch.float16).cpu()
        ntok += len(ids)
        if (i + 1) % 200 == 0:
            print(f"{i+1}/{len(D)} tok={ntok} {(time.time()-t0)/60:.1f}min", flush=True)
    # pairs 从旧 g2state.pt 复制（同一对照）
    old = torch.load(f"{a.data}/g2state.pt", map_location="cpu")
    torch.save(dict(state2=state2, layers=layers, pairs=old["pairs"]),
               f"{a.data}/g2state2.pt")
    gb = sum(v.numel() * 2 for v in state2.values()) / 1e9
    print(f"DONE {len(state2)} seqs, {ntok} tokens, {gb:.1f} GB", flush=True)

if __name__ == "__main__":
    main()
