"""C8 辅臂 B 预计算（GOAL_R2 §辅臂B / PREREG_R2 C8）：R1 冻结 delta-rule 状态 S_t。

R1 配方（runs/ft_q3/nets.pt，base=Qwen3-8B-Base）：
  逐段增量（R1 p3_latency 部署口径）：每段独立前向（无 past）取层 18/27 的 decoder 输出拼接
  [T, 8192] → DeltaWrite(8192, H8, dk128, dv128, decay=none) 增量 → S_t [8,128,128]。
  段 0 = HEADER + 【背景资料】 + system；段 t = "用户：…\nSamantha：…\n"（R1 g2_state2.py 文本格式）。
存 r2/runs/c8/state_S.pt：dict[(did, t)] -> fp16 tensor [8,128,128]，t = 已处理段 0..t（含）。
  读出轮 t 的 mem 用 S_{t-1}（与 H1 时序一致：读 t 用系统 + 轮 0..t-1 之后的状态）。
用法: c8_precompute.py --gpu 3 --data r2/data/v3_train.jsonl,r2/data/v3_val.jsonl
"""
import argparse, sys, os, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/cache/zhangjing/samantha/code")
from train_g2v2 import DeltaWrite   # R1 只读代码

ROOT = "/cache/zhangjing/samantha"
BASE = "/cache/zhangjing/models/Qwen3-8B-Base"
HEADER = "以下是用户和语音助手 Samantha 的电话通话记录。\n\n"


def seg0_text(d):
    return HEADER + "【背景资料】\n" + d["system"] + "\n\n"


def segt_text(d, t):
    tr = d["turns"][t]
    return f"用户：{tr['user']}\nSamantha：{tr['assistant']}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--data", default=f"{ROOT}/r2/data/v3_train.jsonl,{ROOT}/r2/data/v3_val.jsonl")
    ap.add_argument("--out", default=f"{ROOT}/r2/runs/c8/state_S.pt")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    dev = a.gpu

    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16,
                                                device_map={"": dev}).eval()
    L = len(base.model.layers)
    hist = [L // 2, 3 * L // 4]          # Qwen3-8B: [18, 27]
    buf = {ly: [] for ly in hist}
    for ly in hist:
        base.model.layers[ly].register_forward_hook(
            (lambda b: lambda mod, inp, out: b.append(out[0] if isinstance(out, tuple) else out))(buf[ly]))

    dw = DeltaWrite(2 * base.config.hidden_size, 8, 128, 128, decay="none")
    ck = torch.load(f"{ROOT}/runs/ft_q3/nets.pt", map_location="cpu", weights_only=False)
    dw.load_state_dict(ck["dw"]); dw.to(dev).float().eval()
    for p in dw.parameters():
        p.requires_grad_(False)

    S = {}
    t0 = __import__("time").time()
    ndlg = 0
    for path in a.data.split(","):
        for line in open(path):
            d = json.loads(line)
            s = None
            for t in range(len(d["turns"])):
                txt = seg0_text(d) if t == 0 else segt_text(d, t)
                ids = torch.tensor([tok(txt, add_special_tokens=(t == 0)).input_ids], device=dev)
                for b in buf.values():
                    b.clear()
                with torch.no_grad():
                    base(input_ids=ids)
                h = torch.cat([b[0][0] for b in buf.values()], -1).float()   # [T, 8192]
                with torch.no_grad():
                    s = dw(h, initial_state=s)                               # [8,128,128]
                S[(d["id"], t)] = s.to(torch.float16).cpu()
            ndlg += 1
            if ndlg % 100 == 0:
                print(f"{ndlg} dialogs, {len(S)} states, {(__import__('time').time()-t0)/60:.1f}min",
                      flush=True)
    torch.save(dict(S=S, hist=hist, ckpt="runs/ft_q3/nets.pt"), a.out)
    gb = sum(v.numel() * 2 for v in S.values()) / 1e9
    print(f"DONE {ndlg} dialogs {len(S)} states {gb:.1f} GB -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
