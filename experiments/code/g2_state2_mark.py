"""Samantha G2 B3 特征（顾问 R5 修法 2）：轮次边界标记版 g2state2。

在 g2_state2.py 的逐 token 特征 [T,7168] 后拼 3 维标记（R5：让 β 有依据区分
「profile 段」和「闲聊」）：
  [is_profile, turn_norm, is_user]
  is_profile: token 在 HEADER+【背景资料】system 段 → 1
  turn_norm:   第几轮 / 总轮数（profile=0）
  is_user:     用户话语 → 1，Samantha 话语 → 0，profile/HEADER → 0.5
对齐用 fast tokenizer 的 offset_mapping（token 中心字符 → 所属段）。
输出 g2state2_mark.pt（hist_dim=7171，train_g2v2.py 自动适配）。
用法: python g2_state2_mark.py --base $M/Qwen2.5-7B --data results/r_qwen25_v2 --gpu 3
"""
import argparse, glob, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"

def text_trunc_segs(d):
    """返回 (full_text, bounds)，bounds = [(char_start, char_end, tag), ...]，
    tag = ("profile",0) / ("user",i) / ("asst",i)。与 g2_state2.text_trunc 逐字节同文。"""
    segs = [(HEADER + "【背景资料】\n" + d["system"] + "\n\n", ("profile", 0))]
    for i, t in enumerate(d["turns"][:-1]):
        segs.append((f"用户：{t['user']}\n", ("user", i)))
        segs.append((f"Samantha：{t['assistant']}\n", ("asst", i)))
    full, bounds, pos = "", [], 0
    for txt, tag in segs:
        full += txt
        bounds.append((pos, pos + len(txt), tag))
        pos += len(txt)
    return full, bounds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--gpu", type=int, default=3)
    a = ap.parse_args(); dev = f"cuda:{a.gpu}"
    tok = AutoTokenizer.from_pretrained(a.base)
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16,
                                             device_map={"": a.gpu}).eval()
    L = len(m.model.layers)
    layers = [L // 2, 3 * L // 4]
    buf = {ly: [] for ly in layers}
    for ly in layers:
        m.model.layers[ly].register_forward_hook(
            (lambda b: lambda mod, inp, out: b.append(out[0] if isinstance(out, tuple) else out))(buf[ly]))

    D = [json.loads(l) for f in sorted(glob.glob("data/v2_*.jsonl")) for l in open(f)]
    state2 = {}
    t0 = time.time(); ntok = 0
    for i, d in enumerate(D):
        full, bounds = text_trunc_segs(d)
        enc = tok(full, add_special_tokens=True, return_offsets_mapping=True)
        ids, offs = enc.input_ids, enc.offset_mapping
        nturn = max(1, len(d["turns"]) - 1)
        marks = torch.empty(len(ids), 3, dtype=torch.float16)
        for j, (cs, ce) in enumerate(offs):
            mid = (cs + ce) / 2 if ce > cs else cs      # special token (0,0) → 0
            tag = next((t for s, e, t in bounds if s <= mid < e), ("profile", 0))
            kind, ti = tag
            marks[j, 0] = 1.0 if kind == "profile" else 0.0
            marks[j, 1] = (ti + 1) / nturn if kind != "profile" else 0.0
            marks[j, 2] = 1.0 if kind == "user" else (0.0 if kind == "asst" else 0.5)
        for b in buf.values(): b.clear()
        with torch.no_grad():
            m(input_ids=torch.tensor([ids], device=dev))
        h = torch.cat([b[0][0] for b in buf.values()], -1)  # [T, 7168]
        state2[d["id"]] = torch.cat([h.to(torch.float16).cpu(), marks], -1)  # [T, 7171]
        ntok += len(ids)
        if (i + 1) % 200 == 0:
            print(f"{i+1}/{len(D)} tok={ntok} {(time.time()-t0)/60:.1f}min", flush=True)
    old = torch.load(f"{a.data}/g2state.pt", map_location="cpu")
    torch.save(dict(state2=state2, layers=layers, pairs=old["pairs"], marked=True),
               f"{a.data}/g2state2_mark.pt")
    gb = sum(v.numel() * 2 for v in state2.values()) / 1e9
    print(f"DONE {len(state2)} seqs, {ntok} tokens, {gb:.1f} GB", flush=True)

if __name__ == "__main__":
    main()
