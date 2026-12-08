"""H1（PREREG_R2 §2/§4）：多段循环写入 + 截断 BPTT 训练 + val teacher-forced KL 恢复率。

写入步（每轮结束后）：past = mem_{t-1}（槽位置 0..M-1），输入 = 本轮 token（位置 M..）
+ M 个可学习写入 token（位置 0..M-1，与旧槽同位），挂 LoRA；取写入 token 各层 KV 为 mem_t。
profile/system 为第 0 段（past=None）。位置 id 不随轮数增长。
读出/teacher/生成：主配置不挂 adapter（LoRALinear.enabled=False 时数值等于原模型）。
训练 loss：KL(teacher‖student)，teacher = C0 完整前缀，top-64 缓存（PREREG 允许 top-k 缓存），
topk 内重归一（近似，REPORT 注明）；截断 BPTT 每 k 段 backward 后 detach mem。
评测：val 逐点 teacher / C3′(短窗无 profile) / C7(mem+短窗) 三前向，全词表精确 KL，
按轮 token 均值；R = (KL_C3′−KL_C7)/KL_C3′，深度桶 [1,10]/[11,20]/[21,40]/[41,60]/[61,+]。
采样轮（训练与评测同规则）：t%5==2 ∪ 全部探针轮，t≥2（第 1 轮无短窗，不取）。

用法:
  h1_train.py --mode teacher --data r2/data/v3_train.jsonl --out r2/runs/h1/teacher_train.pt
  h1_train.py --mode sanity --data r2/data/v3_val.jsonl --limit 2
  h1_train.py --mode train --data r2/data/v3_train.jsonl --teacher r2/runs/h1/teacher_train.pt \
             --M 64 --lora_r 16 --k 8 --epochs 2 --ckpt r2/runs/h1/ckpt.pt --gpu 0
  h1_train.py --mode eval --data r2/data/v3_val.jsonl --ckpt r2/runs/h1/ckpt.pt \
             --out r2/results/r_h1_xxx.json --gpu 0 [--shard 0 --nshard 3]
"""
import argparse, json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MP = "/cache/zhangjing/models/Qwen3-8B"
ROOT = "/cache/zhangjing/samantha"
TOPK = 64


# ---------------- LoRA（与 h0_write 一致；off 时严格等于原模型） ----------------
class LoRALinear(nn.Module):
    enabled = True

    def __init__(self, base: nn.Linear, r: int):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(torch.zeros(r, base.in_features, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if type(self).enabled:
            out = out + (x @ self.lora_a.T) @ self.lora_b.T
        return out


def install_lora(model, r):
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and any(k in name for k in
                                              ("q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj")):
            parent, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), attr, LoRALinear(mod, r).to(mod.weight.device))
            n += 1
    return n


def make_cache(model, keys, values):
    """槽 KV [L,1,nkv,M,hd] → 读出 past。直接赋值后必须置 is_initialized（5.5.3 坑）。"""
    c = DynamicCache(config=model.config)
    for l in range(keys.shape[0]):
        c.layers[l].keys = keys[l]
        c.layers[l].values = values[l]
        c.layers[l].is_initialized = True
    return c


def trim_cache(cache, n):
    for l in range(len(cache.layers)):
        if cache.layers[l].keys.shape[2] > n:
            cache.layers[l].keys = cache.layers[l].keys[:, :, :n]
            cache.layers[l].values = cache.layers[l].values[:, :, :n]


def render(tok, msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def render_base(tok, msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False, enable_thinking=False)


def gen_suffix(tok):
    """render − render_base（末条 user 之后）＝ 常量 gen 后缀（含 no-thinking think 块）。"""
    m = [{"role": "user", "content": "x"}]
    s, b = render(tok, m), render_base(tok, m)
    assert s.startswith(b)
    return s[len(b):]


def pair_msgs(d, t):
    """前 t 轮完整 (user,assistant) + 第 t 轮 user（不含 system）。"""
    msgs = []
    for tr in d["turns"][:t]:
        msgs += [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]
    msgs.append({"role": "user", "content": d["turns"][t]["user"]})
    return msgs


def turn_seg_text(tok, d, t):
    """第 t 轮整轮原文（写入步的段落 token，t 从 0 起）。"""
    tr = d["turns"][t]
    return render_base(tok, [{"role": "user", "content": tr["user"]},
                             {"role": "assistant", "content": tr["assistant"]}])


def sampled_turns(d):
    """训练/评测点轮号：t%5==2 ∪ 探针轮，t≥2。"""
    ts = {t for t in range(2, len(d["turns"])) if t % 5 == 2}
    ts |= {p["turn"] for p in d["probes"] if p["turn"] >= 2}
    return sorted(ts)


def win_msgs(d, t):
    """读出步 prompt（C7 学生）：短窗 = 上一轮原文 + 本轮问句。不含 system（在 mem 里）。"""
    w = d["turns"][t - 1]
    return [{"role": "user", "content": w["user"]},
            {"role": "assistant", "content": w["assistant"]},
            {"role": "user", "content": d["turns"][t]["user"]}]


# ---------------- 写入步 / 读出步（均可 checkpoint；fn 入口自设 LoRA 开关，
# 使重算与首算一致——backward 时的全局开关状态不再影响正确性） ----------------
def write_seg(model, ids, wemb, mem_k=None, mem_v=None, ckpt=False, mp=0):
    """一段写入：返回 (keys, values) [L,1,nkv,M,hd]。mem_k None ⇒ 第 0 段。
    mp>0（B 变体「profile 槽保护」）：前 mp 个槽（第 0 段写入后冻结）原样保留，
    本轮只重写后 M-mp 个槽——wemb 只传后 M-mp 个写 token，其位置 id 为 mp..M-1
    （与被替换的旧循环槽同位）。mem_k None 时 mp 无效（第 0 段总是写全部 M 槽）。"""
    M = mp + wemb.shape[1] if (mp and mem_k is not None) else wemb.shape[1]
    keep = M - mp if (mp and mem_k is not None) else M

    def fn(mk, mv, ids_, we_):
        LoRALinear.enabled = True
        past = None if mk is None else make_cache(model, mk, mv)
        S = ids_.shape[1]
        emb = model.get_input_embeddings()(ids_)
        inputs = torch.cat([emb, we_], 1)
        wpos = torch.arange(mp, M, device=ids_.device) if (mp and mk is not None) \
            else torch.arange(M, device=ids_.device)
        pos = torch.cat([torch.arange(M, M + S, device=ids_.device), wpos]).unsqueeze(0)
        o = model.model(inputs_embeds=inputs, position_ids=pos,
                        past_key_values=past, use_cache=True)
        pc = o.past_key_values
        L = len(pc.layers)
        ks = torch.stack([pc.layers[l].keys[:, :, -keep:] for l in range(L)])
        vs = torch.stack([pc.layers[l].values[:, :, -keep:] for l in range(L)])
        if mp and mk is not None:
            ks = torch.cat([mk[:, :, :, :mp], ks], 3)
            vs = torch.cat([mv[:, :, :, :mp], vs], 3)
        return ks, vs

    if ckpt:
        return checkpoint(fn, mem_k, mem_v, ids, wemb, use_reentrant=False)
    return fn(mem_k, mem_v, ids, wemb)


def read_kl(model, mem_k, mem_v, prompt_ids, reply_ids, tids, tlp, ckpt=False):
    """读出步 KL(teacher_topk‖student)，teacher top-k 内重归一。返回标量。"""
    def fn(mk, mv, pi_, ri_, tids_, tlp_):
        LoRALinear.enabled = False
        rlen = ri_.shape[1]
        c = make_cache(model, mk, mv)
        o = model(input_ids=torch.cat([pi_, ri_], 1), past_key_values=c,
                  logits_to_keep=rlen + 1)
        s_lp = F.log_softmax(o.logits[0, :rlen].float(), -1)
        p = F.softmax(tlp_.float(), -1)
        s_at = s_lp.gather(-1, tids_.long())
        return (p * (tlp_.float() - s_at)).sum(-1).mean()

    if ckpt:
        return checkpoint(fn, mem_k, mem_v, prompt_ids, reply_ids, tids, tlp, use_reentrant=False)
    return fn(mem_k, mem_v, prompt_ids, reply_ids, tids, tlp)


def load_dialogs(paths):
    ds = {}
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            ds[d["id"]] = d
    return ds


# ---------------- teacher 预计算（增量前向 + cache 回剪，top-64 缓存） ----------------
@torch.no_grad()
def teacher_pass(model, tok, ds, ids_list, out_path):
    LoRALinear.enabled = False  # teacher = 原模型，防御性关闭
    G = torch.tensor([tok(gen_suffix(tok), add_special_tokens=False).input_ids], device=model.device)
    t0, out = time.time(), []
    for did in ids_list:
        d = ds[did]
        cache, prev = None, None
        for t in sampled_turns(d):
            msgs = [{"role": "system", "content": d["system"]}] + pair_msgs(d, t)
            base = torch.tensor(tok(render_base(tok, msgs), add_special_tokens=False).input_ids,
                                device=model.device).unsqueeze(0)
            ok = cache is not None and prev is not None and base.shape[1] >= prev.shape[1] \
                and bool(torch.equal(base[0, :prev.shape[1]], prev[0]))
            if not ok:  # 边界未对齐（不应发生）或首点：整段重算
                cache = model(input_ids=base, use_cache=True, logits_to_keep=1).past_key_values
            else:
                diff = base[:, prev.shape[1]:]
                cache = model(input_ids=diff, past_key_values=cache, use_cache=True,
                              logits_to_keep=1).past_key_values
            prev = base
            ri = torch.tensor([tok(d["turns"][t]["assistant"], add_special_tokens=False).input_ids],
                              device=model.device)
            rlen = ri.shape[1]
            o = model(input_ids=torch.cat([G, ri], 1), past_key_values=cache,
                      logits_to_keep=rlen + 1)
            lp = F.log_softmax(o.logits[0, :rlen].float(), -1)
            tv, ti = lp.topk(TOPK, -1)
            out.append(dict(did=did, turn=t, rlen=rlen,
                            ids=ti.to(torch.int32).cpu(), lp=tv.half().cpu()))
            trim_cache(cache, base.shape[1])
        if len(out) % 500 < len(sampled_turns(d)):
            print(f"{len(out)} points {(time.time()-t0)/60:.1f}min", flush=True)
    torch.save(out, out_path)
    print(f"teacher saved {len(out)} points -> {out_path} {(time.time()-t0)/60:.1f}min", flush=True)


# ---------------- 训练（截断 BPTT，逐对话） ----------------
def train_mode(a, model, tok, wtok, ds, train_ids):
    tc = torch.load(a.teacher, map_location="cpu")
    tmap = {(x["did"], x["turn"]): x for x in tc}
    print(f"teacher points: {len(tmap)}", flush=True)
    dialogs = [i for i in train_ids if any((i, t) in tmap for t in sampled_turns(ds[i]))]
    print(f"train dialogs with points: {len(dialogs)}", flush=True)
    opt = torch.optim.AdamW([
        dict(params=[wtok], lr=a.lr_w),
        dict(params=[m for n, m in model.named_parameters() if "lora_" in n], lr=a.lr_l)],
        weight_decay=0.0)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        order = list(dialogs)
        random.Random(20261205 + ep).shuffle(order)
        for di, did in enumerate(order):
            d = ds[did]
            dpts = [t for t in sampled_turns(d) if (did, t) in tmap]
            LoRALinear.enabled = True
            sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids],
                                  device=model.device)
            wemb = wtok.to(model.device).to(torch.bfloat16).unsqueeze(0)
            mem_k, mem_v = write_seg(model, sys_ids, wemb, ckpt=True)
            chunk, nseg = [], 0
            for t in range(len(d["turns"])):
                if t in dpts:
                    x = tmap[(did, t)]
                    pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                      device=model.device)
                    ri = torch.tensor([tok(d["turns"][t]["assistant"], add_special_tokens=False).input_ids],
                                      device=model.device)
                    chunk.append(read_kl(model, mem_k, mem_v, pi, ri,
                                        x["ids"].to(model.device), x["lp"].to(model.device).float(),
                                        ckpt=True))
                # 段边界放在「本轮读之后、本轮写之前」：读 r_t 恒与本 chunk 内的写 w_{t-1} 同图。
                # 若放在写之后，下一 chunk 首个读用的是刚 detach 的 mem，loss 无梯度（崩溃根因）。
                if nseg == a.k or t == len(d["turns"]) - 1:
                    if chunk:
                        loss = torch.stack(chunk).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            [wtok] + [m for _, m in model.named_parameters() if "lora_" in _], 1.0)
                        opt.step()
                        if step % 50 == 0:
                            print(f"ep{ep} dlg{di}/{len(order)} step{step} loss {loss.item():.4f} "
                                  f"{(time.time()-t0)/60:.1f}min", flush=True)
                        step += 1
                    mem_k, mem_v = mem_k.detach(), mem_v.detach()
                    chunk, nseg = [], 0
                    if t == len(d["turns"]) - 1:
                        break  # 末轮：读已并入本 chunk，不再写（无后续读）
                seg = torch.tensor([tok(turn_seg_text(tok, d, t), add_special_tokens=False).input_ids],
                                   device=model.device)
                mem_k, mem_v = write_seg(model, seg, wemb[:, a.mp:] if a.mp else wemb,
                                         mem_k, mem_v, ckpt=True, mp=a.mp)
                nseg += 1
        torch.save(dict(wtok=wtok.detach().cpu(),
                        lora={n: m.detach().cpu() for n, m in model.named_parameters() if "lora_" in n},
                        M=a.M, lora_r=a.lora_r, k=a.k, mp=a.mp, step=step), a.ckpt)
    print("ckpt saved", a.ckpt, flush=True)


# ---------------- 评测（全词表精确 KL；teacher/C3′/C7 三前向） ----------------
BUCKETS = [(1, 10), (11, 20), (21, 40), (41, 60), (61, 10 ** 9)]


def bidx(t):
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= t <= hi:
            return i
    return 0


@torch.no_grad()
def eval_mode(a, model, tok, wtok, ds, val_ids):
    ck = torch.load(a.ckpt, map_location="cpu")
    wtok.data.copy_(ck["wtok"].to(wtok.dtype))
    for n, m in model.named_parameters():
        if "lora_" in n:
            m.data.copy_(ck["lora"][n].to(m.dtype))
    assert ck["M"] == a.M
    mp = a.mp or ck.get("mp", 0)   # eval 以 ckpt 里存的 mp 为准（兼容旧 ckpt）
    wemb = wtok.to(model.device).to(torch.bfloat16).unsqueeze(0)
    recs = []
    t0 = time.time()
    sel = [i for i in val_ids if i % a.nshard == a.shard]
    for did in sel:
        d = ds[did]
        LoRALinear.enabled = True
        sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
        mem_k, mem_v = write_seg(model, sys_ids, wemb)
        LoRALinear.enabled = False  # 复位：teacher/C3′/C7 读出一律原模型注意力
        st = set(sampled_turns(d))
        for t in range(len(d["turns"])):
            if t in st:
                ri = torch.tensor([tok(d["turns"][t]["assistant"], add_special_tokens=False).input_ids],
                                  device=model.device)
                rlen = ri.shape[1]
                # teacher：完整前缀（含 system）
                tmsgs = [{"role": "system", "content": d["system"]}] + pair_msgs(d, t)
                ti = torch.cat([torch.tensor([tok(render(tok, tmsgs), add_special_tokens=False).input_ids],
                                             device=model.device), ri], 1)
                t_lp = F.log_softmax(model(input_ids=ti, logits_to_keep=rlen + 1).logits[0, :rlen].float(), -1)
                # C3′：短窗（上一轮）无 profile（消息同 win_msgs，但无 mem past）
                c3 = torch.cat([torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                     device=model.device), ri], 1)
                c3_lp = F.log_softmax(model(input_ids=c3, logits_to_keep=rlen + 1).logits[0, :rlen].float(), -1)
                # C7：mem + 短窗 + 问句（= win_msgs，与训练读出一致）
                pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                  device=model.device)
                c = make_cache(model, mem_k, mem_v)
                o = model(input_ids=torch.cat([pi, ri], 1), past_key_values=c, logits_to_keep=rlen + 1)
                s_lp = F.log_softmax(o.logits[0, :rlen].float(), -1)
                kl3 = (t_lp.exp() * (t_lp - c3_lp)).sum(-1).mean().item()
                kl7 = (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean().item()
                recs.append(dict(did=did, turn=t, rlen=rlen, kl3=kl3, kl7=kl7))
            seg = torch.tensor([tok(turn_seg_text(tok, d, t), add_special_tokens=False).input_ids],
                               device=model.device)
            mem_k, mem_v = write_seg(model, seg, wemb[:, mp:] if mp else wemb, mem_k, mem_v, mp=mp)
            LoRALinear.enabled = False
        if len(recs) % 200 < 3:
            print(f"{len(recs)} points {(time.time()-t0)/60:.1f}min", flush=True)
    # 聚合
    kl3 = sum(r["kl3"] for r in recs) / len(recs)
    kl7 = sum(r["kl7"] for r in recs) / len(recs)
    R = (kl3 - kl7) / kl3
    bk = {}
    for i, (lo, hi) in enumerate(BUCKETS):
        rs = [r for r in recs if lo <= r["turn"] <= hi]
        if not rs:
            continue
        b3 = sum(r["kl3"] for r in rs) / len(rs)
        b7 = sum(r["kl7"] for r in rs) / len(rs)
        bk[f"{lo}-{hi if hi < 10**9 else '+'}"] = dict(n=len(rs), kl3=b3, kl7=b7, R=(b3 - b7) / b3)
    gate2 = None
    if "1-10" in bk and "61-+" in bk:
        gate2 = bool(bk["61-+"]["R"] >= 0.7 * bk["1-10"]["R"])
    out = dict(created=time.strftime("%F %T"), ckpt=a.ckpt, shard=a.shard, nshard=a.nshard,
               n_points=len(recs), kl3=kl3, kl7=kl7, R=R, buckets=bk, mp=mp,
               gate1_pass=bool(R >= 0.60), gate2_pass=gate2, per_point=recs)
    p = a.out or f"{ROOT}/r2/results/r_h1_M{a.M}_r{a.lora_r}_k{a.k}.json"
    if a.nshard > 1:
        p += f".s{a.shard}"
    json.dump(out, open(p, "w"), ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_point"}, ensure_ascii=False, indent=1))
    print("written", p)


# ---------------- sanity：机器体检（形状/梯度/checkpoint 等价） ----------------
def sanity_mode(a, model, tok, wtok, ds, ids):
    d = ds[ids[0]]
    wemb = wtok.to(model.device).to(torch.bfloat16).unsqueeze(0)
    sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
    mem_k, mem_v = write_seg(model, sys_ids, wemb)
    print("seg0:", mem_k.shape, mem_k.dtype, "grad:", mem_k.requires_grad)  # [L,1,nkv,M,hd]
    t = sampled_turns(d)[0]
    seg = torch.tensor([tok(turn_seg_text(tok, d, t), add_special_tokens=False).input_ids], device=model.device)
    mem_k2, mem_v2 = write_seg(model, seg, wemb, mem_k, mem_v)
    print("seg1:", mem_k2.shape, "grad:", mem_k2.requires_grad)
    # KL 路径 + 梯度（teacher 前向无梯度）
    ri = torch.tensor([tok(d["turns"][t]["assistant"], add_special_tokens=False).input_ids], device=model.device)
    rlen = ri.shape[1]
    tmsgs = [{"role": "system", "content": d["system"]}] + pair_msgs(d, t)
    ti = torch.cat([torch.tensor([tok(render(tok, tmsgs), add_special_tokens=False).input_ids],
                                  device=model.device), ri], 1)
    with torch.no_grad():
        t_lp = F.log_softmax(model(input_ids=ti, logits_to_keep=rlen + 1).logits[0, :rlen].float(), -1)
    tv, tk = t_lp.topk(TOPK, -1)
    pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids], device=model.device)
    loss = read_kl(model, mem_k2, mem_v2, pi, ri, tk, tv)
    print("read kl:", loss.item())
    loss.backward()
    g1 = wtok.grad.abs().sum().item()
    g2 = model.model.layers[0].self_attn.q_proj.lora_b.grad.abs().sum().item()
    print("grad wtok:", g1, "grad lora_b[0]:", g2)
    # checkpoint 等价：同输入 detach 重建，ckpt 与直算一致
    model.zero_grad(set_to_none=True)
    l1 = read_kl(model, mem_k2.detach(), mem_v2.detach(), pi, ri, tk, tv, ckpt=True)
    l2 = read_kl(model, mem_k2.detach(), mem_v2.detach(), pi, ri, tk, tv, ckpt=False)
    print("ckpt vs direct:", f"{l1.item():.6f} {l2.item():.6f} diff {abs(l1.item()-l2.item()):.2e}")
    # 写入步 checkpoint 等价
    k1, _ = write_seg(model, seg, wemb, mem_k2.detach(), mem_v2.detach(), ckpt=True)
    k2b, _ = write_seg(model, seg, wemb, mem_k2.detach(), mem_v2.detach(), ckpt=False)
    print("write ckpt vs direct max diff:", (k1 - k2b).abs().max().item())
    print("SANITY OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["teacher", "train", "eval", "sanity"], required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--bs", type=int, default=1, help="保留参数，当前逐对话 B=1")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr_w", type=float, default=5e-4)
    ap.add_argument("--lr_l", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0, help="sanity/teacher 截断对话数")
    ap.add_argument("--mp", type=int, default=0,
                    help="B 变体：前 mp 个槽自第 0 段写入后冻结不重写（0=原 H1）")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MP)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": a.gpu})
    if a.mode != "teacher":  # eval 也必须装：否则 ckpt 加载循环空转，mem 退化为基座写入
        n_lora = install_lora(model, a.lora_r)
        for n, p in model.named_parameters():
            p.requires_grad_("lora_" in n)
        print(f"lora mods {n_lora}", flush=True)
    rng = torch.Generator().manual_seed(20261205)
    common = [tok(t, add_special_tokens=False).input_ids[0] for t in
              ["，", "。", "的", "了", "我", "你", "是", "在", "有", "呢"]]
    pick = torch.randint(len(common), (a.M,), generator=rng)
    init_ids = torch.tensor(common, device=model.device)[pick.to(model.device)]
    wtok = nn.Parameter(model.get_input_embeddings()(init_ids).clone().float())
    ds = load_dialogs(a.data)
    split = json.load(open(f"{ROOT}/r2/data/split_v3.json"))
    ids = [i for i in (split["train"] if a.mode in ("teacher", "train", "sanity") else split["val"]) if i in ds]
    if a.mode == "teacher" and a.nshard > 1:  # 分片并行：各写 .s{shard}，另脚本合并
        ids = [i for i in ids if i % a.nshard == a.shard]
    if a.limit:
        ids = ids[:a.limit]
    if a.mode == "train" and a.limit:   # pilot 用：截断训练对话数（teacher 点缺自动跳过）
        ids = ids[:a.limit]
    print(f"mode {a.mode}: {len(ds)} dialogs, {len(ids)} used, M {a.M}", flush=True)

    if a.mode == "teacher":
        out = a.out
        if a.nshard > 1:
            out += f".s{a.shard}"
        teacher_pass(model, tok, ds, ids, out)
    elif a.mode == "sanity":
        sanity_mode(a, model, tok, wtok, ds, ids)
    elif a.mode == "train":
        assert a.teacher, "--teacher 必填"
        train_mode(a, model, tok, wtok, ds, ids)
    else:
        assert a.ckpt, "--ckpt 必填"
        eval_mode(a, model, tok, wtok, ds, ids)


if __name__ == "__main__":
    main()
