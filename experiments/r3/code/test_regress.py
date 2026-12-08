"""回归断言（R41 ⓶，固化 12-06 的两项手测）——R-rep 实现正确性，可单独跑。

断言 A（分段前向一致性）：块预前向（RepStore.add：past=None、位置 0..n-1、K 逆旋转存
  基准 + fp16 CPU 往返）→ make_rep_past 以空前缀拼回（重旋转到原位 0..n-1）→ 问题前向，
  与「整段一次前向」同输入比 first-token logits——两者预测同一生成首 token，KV 与位置
  完全同构，差只剩 fp 往返噪声（R41 容差 < 1.0；12-06 手测 0.22）。
断言 B（块 KV 读出三元组）：事实轮在短窗外——B0 答错 / 同轮文本插当前问题紧前答对 /
  同轮 KV 块紧前拼进 past 也答对（v1_eval Rrep 分支同款路径）。证明 R-rep 机制无 bug，
  此前 smoke 全 0 是检索质量固有弱而非实现错。

用法: $PY -I test_regress.py --gpu 0
"""
import argparse, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_train import LoRALinear, install_lora, make_cache, write_seg, render, win_msgs, turn_seg_text
from h2_eval import greedy
from v1_eval import RepStore, make_rep_past, pair_of, MP, CKPT


def assert_A(model, tok, dev):
    B = render(tok, [{"role": "user", "content": "跟你说件事，我养了一只布偶猫，名字叫雪球。"},
                     {"role": "assistant", "content": "雪球，好可爱的名字！"}])
    Q = render(tok, [{"role": "user", "content": "我的猫叫什么名字来着？"}])
    b_ids = torch.tensor([tok(B, add_special_tokens=False).input_ids], device=dev)
    q_ids = torch.tensor([tok(Q, add_special_tokens=False).input_ids], device=dev)

    # 基准：整段一次前向（past=None，块文本位于 0..n-1），末位 logits 预测生成首 token
    LoRALinear.enabled = False
    ref = model(input_ids=torch.cat([b_ids, q_ids], 1), use_cache=True)
    logits_ref = ref.logits[0, -1].float()

    # 块路由：RepStore.add 预前向 → 空前缀 make_rep_past 拼回（块仍在原位 0..n-1）→ 问题前向
    store = RepStore(model, tok, 16)
    store.add(B, 0)
    cfg = model.config
    z = torch.zeros(cfg.num_hidden_layers, 1, cfg.num_key_value_heads, 0, cfg.head_dim,
                    dtype=torch.bfloat16, device=dev)
    past = make_rep_past(model, make_cache(model, z, z.clone()), [store.blocks[0]])
    blk = model(input_ids=q_ids, past_key_values=past, use_cache=False)
    logits_blk = blk.logits[0, -1].float()

    d = float((logits_ref - logits_blk).abs().max())
    same = int(logits_ref.argmax()) == int(logits_blk.argmax())
    print(f"A: first-token logits 最大差 {d:.3f}，argmax {'一致' if same else '不一致'}", flush=True)
    assert same, (int(logits_ref.argmax()), int(logits_blk.argmax()))
    assert d < 1.0, f"分段前向 logits 差 {d:.3f} >= 1.0"


def assert_B(model, tok, dev):
    d = {"system": "你是 Samantha，用户的语音助手，回答要简短自然。",
         "turns": [
             {"user": "跟你说件事，我养了一只布偶猫，名字叫雪球。",
              "assistant": "雪球，好可爱的名字！布偶猫性格温顺，毛也漂亮。"},
             {"user": "最近降温了，早上出门有点冷。",
              "assistant": "是啊，记得多穿一件，别着凉了。"},
             {"user": "今天忙了一天，终于下班了。",
              "assistant": "辛苦啦，回家好好休息一下。"},
             {"user": "对了，我的猫叫什么名字来着？",
              "assistant": ""}],
         "probes": []}
    t, KEY = 3, "雪球"

    ck = torch.load(CKPT, map_location="cpu")
    install_lora(model, ck["lora_r"])
    for n_, p_ in model.named_parameters():
        if "lora_" in n_:
            p_.data.copy_(ck["lora"][n_].to(p_.dtype))
    wemb = torch.nn.Parameter(ck["wtok"]).to(dev).to(torch.bfloat16).unsqueeze(0)
    sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=dev)
    mem_k, mem_v = write_seg(model, sys_ids, wemb)
    mem_past = make_cache(model, mem_k, mem_v)

    wm = win_msgs(d, t)   # 短窗 = 轮 2（不含事实轮 0）
    # ① B0：短窗读出，事实不在上下文 → 应答错
    g0 = greedy(model, tok, torch.tensor(
        [tok(render(tok, wm), add_special_tokens=False).input_ids], device=dev), past=mem_past)
    # ② 事实轮文本插当前问题紧前（R-goldC 插法）→ 应答对
    msgs = wm[:-1] + pair_of(d, 0) + [wm[-1]]
    g1 = greedy(model, tok, torch.tensor(
        [tok(render(tok, msgs), add_special_tokens=False).input_ids], device=dev), past=mem_past)
    # ③ 事实轮 KV 块紧前拼进 past（v1_eval Rrep 分支同款路径，直接选中块不走检索）
    full = render(tok, wm)
    c0 = full.rindex(wm[-1]["content"])
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    s = next(i for i, (a_, b_) in enumerate(enc.offset_mapping) if b_ > c0)
    w_past = model(input_ids=torch.tensor([enc.input_ids[:s]], device=dev),
                   past_key_values=mem_past, use_cache=True).past_key_values
    store = RepStore(model, tok, 16)
    store.add(turn_seg_text(tok, d, 0), 0)
    past = make_rep_past(model, w_past, [store.blocks[0]])
    g2 = greedy(model, tok, torch.tensor([enc.input_ids[s:]], device=dev), past=past)

    print(f"B  B0   ：{g0}", flush=True)
    print(f"B  文本 ：{g1}", flush=True)
    print(f"B  KV块 ：{g2}", flush=True)
    assert KEY not in g0, f"B0 应答错（不含「{KEY}」）：{g0}"
    assert KEY in g1, f"文本紧前应答对（含「{KEY}」）：{g1}"
    assert KEY in g2, f"KV 块紧前应答对（含「{KEY}」）：{g2}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    dev = a.gpu
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": dev}).eval()
    print("== 断言 A：分段前向一致性（块拼回 vs 整段一次前向）==", flush=True)
    assert_A(model, tok, dev)
    print("A PASS", flush=True)
    print("== 断言 B：块 KV 读出三元组（B0 错 / 文本对 / KV 块对）==", flush=True)
    assert_B(model, tok, dev)
    print("B PASS", flush=True)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
