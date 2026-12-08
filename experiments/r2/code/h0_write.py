"""H0 冒烟（PREREG_R2 §3）：单段（profile/system）写进 M=64 KV 槽，Qwen3-8B no-thinking。

写入步：序列 = [system/profile 原文 token（位置 M..M+L-1）, M 个可学习写入 token（位置 0..M-1）]，
挂 LoRA（attn+mlp，r=--lora_r，B 零初始化），use_cache 前向后取写入 token 各层 KV（[-M:]）为 mem。
位置约定（GOAL_R2 §2）：槽固定 0..M-1，其余 token 一律从 M 起排；写入时槽的位置与读出时一致。
读出步：past = mem + 短窗（上一轮原文，不含 system）+ 探针问句；主配置不挂 adapter
（LoRALinear.enabled=False 时数值上严格等于原模型——B 零初始化 + 开关）。
训练：train 集 profile 探针轮，teacher = C0（完整前缀）teacher-forced，loss = KL(teacher‖student)。
判据：val profile 探针 ≥ C3p − 10pp；val 正常轮（≥50）循环率 ≤ C0 + 2pp。
用法:
  h0_write.py --mode train --data r2/data/v3_*.jsonl --gpu 0
  h0_write.py --mode eval  --data r2/data/v3_*.jsonl --ckpt runs/h0/ckpt.pt --gpu 0
"""
import argparse, glob, json, math, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MP = "/cache/zhangjing/models/Qwen3-8B"
ROOT = "/cache/zhangjing/samantha"


# ---------------- LoRA（可开关；off 时严格等于原模型） ----------------
class LoRALinear(nn.Module):
    enabled = True  # 类级开关：写入步 True，读出/teacher/生成 False

    def __init__(self, base: nn.Linear, r: int):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(torch.zeros(r, base.in_features, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))  # b 保持 0 → 初始严格等价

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


def mem_from_write(model, tok, texts, wtok, bs=4):
    """写入步（批量，左 padding，write token 在序列末尾）→ 每层 [B, nkv, M, hd]。"""
    outs_k, outs_v = [], []
    for b0 in range(0, len(texts), bs):
        batch = texts[b0:b0 + bs]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=True).to(model.device)
        am = enc.attention_mask
        B, S = am.shape
        L = am.sum(1)  # 各条真实长度
        M = wtok.shape[0]
        ids = enc.input_ids
        emb = model.get_input_embeddings()(ids)  # [B, S, d]
        we = wtok.to(emb.dtype).unsqueeze(0).expand(B, -1, -1)
        inputs = torch.cat([emb, we], 1)  # [B, S+M, d]，写 token 在末尾（真实 token 之后）
        # 位置：pad 随便（masked）；段落 token M..M+Li-1；写 token 0..M-1
        pos = torch.zeros(B, S + M, dtype=torch.long, device=emb.device)
        for i in range(B):
            pos[i, :S] = torch.where(am[i] > 0, torch.arange(M, M + S, device=emb.device), torch.zeros_like(pos[i, :S]))
        pos[:, S:] = torch.arange(M, device=emb.device).unsqueeze(0)
        am2 = torch.cat([am, torch.ones(B, M, dtype=am.dtype, device=am.device)], 1)
        o = model.model(inputs_embeds=inputs.to(emb.dtype), attention_mask=am2, position_ids=pos, use_cache=True)
        pc = o.past_key_values
        outs_k.append(torch.stack([pc.layers[l].keys[:, :, -M:] for l in range(len(pc.layers))]))
        outs_v.append(torch.stack([pc.layers[l].values[:, :, -M:] for l in range(len(pc.layers))]))
    return torch.cat(outs_k), torch.cat(outs_v)  # 均为 [L, B, nkv, M, hd]


def make_cache(model, keys, values, bidx=0):
    """槽 KV [L, B, nkv, M, hd] → 第 bidx 条的读出 past（读出会往里追加，故每条独立）。
    注意：直接赋 layers[l].keys/values 不会置 is_initialized，读出时 update() 会先
    lazy_initialization 把赋好的 KV 清空——必须手动置 True。"""
    c = DynamicCache(config=model.config)
    for l in range(keys.shape[0]):
        c.layers[l].keys = keys[l, bidx:bidx + 1]
        c.layers[l].values = values[l, bidx:bidx + 1]
        c.layers[l].is_initialized = True
    return c


def render(tok, msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


@torch.no_grad()
def greedy(model, tok, prompt_ids, past=None, max_new=96):
    """统一贪心生成：EOS 或文本级双换行/\n用户 停（R1 教训：id 级检测对 BPE 复合 token 失效）。B=1。
    生成步 = 主配置，不挂 adapter。"""
    LoRALinear.enabled = False
    ids = prompt_ids.to(model.device)
    o = model(input_ids=ids, past_key_values=past, use_cache=True)
    cache = o.past_key_values
    out = []
    for _ in range(max_new):
        nxt = int(o.logits[0, -1].argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        if len(out) % 8 == 0 or len(out) > 80:
            t = tok.decode(out)
            if "\n\n" in t or "\n用户" in t:
                break
        o = model(input_ids=torch.tensor([[nxt]], device=model.device), past_key_values=cache, use_cache=True)
    t = tok.decode(out)
    return t.split("\n\n")[0].split("\n用户")[0].strip()


def rep_score(t):
    """R1 循环率口径（p2_diag.py）：后半文本是否存在某 n-gram 循环。"""
    if len(t) < 12:
        return 1.0
    tail = t[len(t) // 2:]
    for n in (2, 3, 4, 5, 6):
        grams = [tail[i:i + n] for i in range(len(tail) - n)]
        if grams and len(set(grams)) / len(grams) < 0.5:
            return len(set(grams)) / len(grams)
    return 1.0


def load_dialogs(paths):
    ds = {}
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            ds[d["id"]] = d
    return ds


def probe_points(d, cls="profile"):
    """(dialog, probe) 评测/训练点：短窗=上一轮，问句=探针。"""
    pts = []
    for pr in d["probes"]:
        if pr["cls"] != cls:
            continue
        if pr["turn"] < 1:
            continue
        w = d["turns"][pr["turn"] - 1]
        pts.append(dict(did=d["id"], turn=pr["turn"], wu=w["user"], wa=w["assistant"],
                        q=pr["question"], reply=d["turns"][pr["turn"]]["assistant"], probe=pr))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval", "sanity"], required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--ckpt", default=f"{ROOT}/r2/runs/h0/ckpt.pt")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr_w", type=float, default=5e-4)
    ap.add_argument("--lr_l", type=float, default=1e-4)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit_train", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MP)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16, device_map={"": a.gpu})
    n_lora = install_lora(model, a.lora_r)
    for n, p in model.named_parameters():  # 冻结基座（含 LoRALinear 内的 base），只训 lora_*；wtok 独立于 model
        p.requires_grad_("lora_" in n)
    d_model = model.config.hidden_size
    rng = torch.Generator().manual_seed(20261205)
    common = [tok(t, add_special_tokens=False).input_ids[0] for t in
              ["，", "。", "的", "了", "我", "你", "是", "在", "有", "呢"]]
    pick = torch.randint(len(common), (a.M,), generator=rng)
    init_ids = torch.tensor(common, device=model.device)[pick.to(model.device)]
    wtok = nn.Parameter(model.get_input_embeddings()(init_ids).clone().float())
    split = json.load(open(f"{ROOT}/r2/data/split_v3.json"))
    bank = json.load(open(f"{ROOT}/r2/data/probe_bank.json"))
    ds = load_dialogs(a.data)
    train_ids = [i for i in split["train"] if i in ds]
    val_ids = [i for i in split["val"] if i in ds]
    print(f"data: {len(ds)} dialogs, train {len(train_ids)}, val {len(val_ids)}, lora mods {n_lora}", flush=True)

    def eval_points(ids):
        pts = []
        for i in ids:
            pts += probe_points(ds[i], "profile")
        return pts

    def score(reply, pr):
        """PREREG_R2 §6 规则评分：1 对 / 0 错。"""
        if pr["style"] == "implicit":
            ok = (not any(x in reply for x in pr["avoid"])) and any(x in reply for x in bank["food_words"])
            return int(ok)
        hit = any(x in reply for x in pr["expect"])
        if not hit:
            return 0
        pool = bank["pools"].get(pr.get("pool_key", ""), [])
        bad = [x for x in pool if x not in pr["expect"] and x in reply]
        return 0 if bad else 1

    if a.mode == "sanity":
        # 写入→读出链路体检：一条样本，检查 cache 形状/位置/梯度流
        d = ds[train_ids[0]]
        pts = probe_points(d, "profile")
        p = pts[0]
        LoRALinear.enabled = True
        wtok_dev = wtok.to(torch.bfloat16)
        keys, vals = mem_from_write(model, tok, [d["system"]], wtok_dev, bs=1)
        print("write out:", keys.shape, vals.shape, "requires_grad:", keys.requires_grad)
        cache = make_cache(model, keys, vals, bidx=0)
        print("cache seq len:", cache.get_seq_length())
        msgs = [{"role": "user", "content": p["wu"]}, {"role": "assistant", "content": p["wa"]},
                {"role": "user", "content": p["q"]}]
        ids = tok(render(tok, msgs), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        LoRALinear.enabled = False
        o = model(input_ids=ids, past_key_values=cache, use_cache=True)
        print("read logits:", o.logits.shape, "past after:", cache.get_seq_length())
        loss = o.logits.float().pow(2).mean()
        loss.backward()
        print("grad to wtok:", None if wtok.grad is None else wtok.grad.abs().sum().item())
        lb = model.model.layers[0].self_attn.q_proj.lora_b.grad
        print("grad to lora_b[0]:", None if lb is None else lb.abs().sum().item())
        with torch.no_grad():
            gen = greedy(model, tok, ids, past=make_cache(model, keys.detach(), vals.detach(), bidx=0))
        print("gen:", gen[:120])
        print("SANITY OK")
        return

    if a.mode == "train":
        os.makedirs(os.path.dirname(a.ckpt), exist_ok=True)
        pts = []
        for i in train_ids:
            pts += probe_points(ds[i], "profile")
        if a.limit_train:
            pts = pts[:a.limit_train]
        print(f"train points: {len(pts)}", flush=True)
        opt = torch.optim.AdamW([
            dict(params=[wtok], lr=a.lr_w), dict(params=[m for n, m in model.named_parameters() if "lora_" in n], lr=a.lr_l)],
            weight_decay=0.0)
        wtok_dev = None
        step = 0
        t0 = time.time()
        for ep in range(a.epochs):
            random.Random(20261205 + ep).shuffle(pts)
            for b0 in range(0, len(pts), a.bs):
                batch = pts[b0:b0 + a.bs]
                B = len(batch)
                # ---- 写入步（挂 LoRA，梯度） ----
                LoRALinear.enabled = True
                wtok_dev = wtok.to(model.device).to(torch.bfloat16)
                keys, vals = mem_from_write(model, tok, [ds[p["did"]]["system"] for p in batch],
                                            wtok_dev, bs=a.bs)
                # ---- 读出步（无 LoRA，梯度经 cache 流向写入步）----
                # 逐条前向（B 小）：批量右 padding 会把 reply 接到 PAD 之后（位置/切片全错），故逐条无 pad 编码
                LoRALinear.enabled = False
                logps, logts, valid = [], [], []
                for i, p in enumerate(batch):
                    c = make_cache(model, keys, vals, bidx=i)
                    msgs = [{"role": "user", "content": p["wu"]}, {"role": "assistant", "content": p["wa"]},
                            {"role": "user", "content": p["q"]}]
                    pi = tok(render(tok, msgs), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
                    ri = tok(p["reply"], return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
                    PL, rlen = pi.shape[1], ri.shape[1]
                    # 只取尾部 rlen+1 个 logits（P-1..P+R-1），省显存
                    o = model(input_ids=torch.cat([pi, ri], 1), past_key_values=c, use_cache=True,
                              logits_to_keep=rlen + 1)
                    tmsgs = [{"role": "system", "content": ds[p["did"]]["system"]}]
                    for tr in ds[p["did"]]["turns"][:p["turn"]]:
                        tmsgs += [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]
                    tmsgs += [{"role": "user", "content": p["q"]}]
                    tenc = tok(render(tok, tmsgs), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
                    tids = torch.cat([tenc, ri], 1)
                    with torch.no_grad():
                        to = model(input_ids=tids, logits_to_keep=rlen + 1)
                    pl = tenc.shape[1]
                    s_lp = F.log_softmax(o.logits[0, :rlen].float(), -1)
                    t_lp = F.log_softmax(to.logits[0, :rlen].float(), -1)
                    logps.append(s_lp); logts.append(t_lp); valid.append(rlen)
                maxr = max(valid)
                sall = pad_stack(logps, maxr)  # [B, R, V]
                tall = pad_stack(logts, maxr)
                vmask = torch.zeros(B, maxr, dtype=torch.bool, device=sall.device)
                for i, r in enumerate(valid):
                    vmask[i, :r] = True
                kl = (tall.exp() * (tall - sall)).sum(-1)  # [B, R]
                loss = (kl * vmask).sum() / vmask.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([wtok] + [m for _, m in model.named_parameters() if "lora_" in _], 1.0)
                opt.step()
                if step % 20 == 0:
                    print(f"ep{ep} step{step}/{len(pts)//a.bs} loss {loss.item():.4f} {(time.time()-t0)/60:.1f}min", flush=True)
                step += 1
        torch.save(dict(wtok=wtok.detach().cpu(),
                        lora={n: m.detach().cpu() for n, m in model.named_parameters() if "lora_" in n},
                        M=a.M, lora_r=a.lora_r), a.ckpt)
        print("ckpt saved", a.ckpt, flush=True)

    if a.mode == "eval":
        ck = torch.load(a.ckpt, map_location="cpu")
        wtok.data.copy_(ck["wtok"].to(wtok.dtype))
        for n, m in model.named_parameters():
            if "lora_" in n:
                m.data.copy_(ck["lora"][n].to(m.dtype))
        vpts = eval_points(val_ids)
        print(f"val profile probes: {len(vpts)}", flush=True)
        res = dict(H0=[], C3p=[], C0=[])
        t0 = time.time()
        for i, p in enumerate(vpts):
            did = ds[p["did"]]
            msgs = [{"role": "user", "content": p["wu"]}, {"role": "assistant", "content": p["wa"]},
                    {"role": "user", "content": p["q"]}]
            ids = tok(render(tok, msgs), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            LoRALinear.enabled = True
            with torch.no_grad():
                keys, vals = mem_from_write(model, tok, [did["system"]],
                                            wtok.to(model.device).to(torch.bfloat16), bs=1)
            g = greedy(model, tok, ids, past=make_cache(model, keys.detach(), vals.detach(), bidx=0))
            res["H0"].append(score(g, p["probe"]))
            msgs3 = [{"role": "system", "content": did["system"]}] + msgs
            ids3 = tok(render(tok, msgs3), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            res["C3p"].append(score(greedy(model, tok, ids3), p["probe"]))
            tmsgs = [{"role": "system", "content": did["system"]}]
            for tr in did["turns"][:p["turn"]]:
                tmsgs += [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]
            tmsgs += [{"role": "user", "content": p["q"]}]
            ti = tok(render(tok, tmsgs), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            res["C0"].append(score(greedy(model, tok, ti), p["probe"]))
            if i % 25 == 0:
                print(f"{i}/{len(vpts)} H0 {sum(res['H0'])/(i+1):.3f} C3p {sum(res['C3p'])/(i+1):.3f} "
                      f"C0 {sum(res['C0'])/(i+1):.3f} {(time.time()-t0)/60:.1f}min", flush=True)
        # 正常轮循环率：val 长对话抽非探针轮
        normal = []
        for i in val_ids:
            d = ds[i]
            pt = {p["turn"] for p in d["probes"]}
            st = {f["turn"] for f in d["facts"] if f["cls"] in ("mid", "update")}
            for t in range(1, len(d["turns"])):
                if t not in pt and t not in st and t >= 5:
                    normal.append((i, t))
        random.Random(20261205).shuffle(normal)
        normal = normal[:60]
        loops = dict(H0=0, C0=0)
        gens_h0 = []
        for did, t in normal:
            d = ds[did]
            w = d["turns"][t - 1]
            msgs = [{"role": "user", "content": w["user"]}, {"role": "assistant", "content": w["assistant"]},
                    {"role": "user", "content": d["turns"][t]["user"]}]
            ids = tok(render(tok, msgs), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            LoRALinear.enabled = True
            with torch.no_grad():
                keys, vals = mem_from_write(model, tok, [d["system"]],
                                            wtok.to(model.device).to(torch.bfloat16), bs=1)
            g = greedy(model, tok, ids, past=make_cache(model, keys.detach(), vals.detach(), bidx=0))
            loops["H0"] += int(rep_score(g) < 1.0)
            gens_h0.append(g)
            tmsgs = [{"role": "system", "content": d["system"]}]
            for tr in d["turns"][:t]:
                tmsgs += [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]
            tmsgs += [{"role": "user", "content": d["turns"][t]["user"]}]
            ti = tok(render(tok, tmsgs), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            loops["C0"] += int(rep_score(greedy(model, tok, ti)) < 1.0)
        think = sum("<think" in g for g in gens_h0)
        out = dict(created=time.strftime("%F %T"), n_val_probes=len(vpts), n_normal=len(normal),
                   acc=dict(H0=sum(res["H0"]) / max(1, len(res["H0"])), C3p=sum(res["C3p"]) / max(1, len(res["C3p"])),
                            C0=sum(res["C0"]) / max(1, len(res["C0"]))),
                   gate1_pass=None, loop=loops, think_hits=think,
                   per_point=dict(H0=res["H0"], C3p=res["C3p"], C0=res["C0"]))
        acc_h0, acc_3p = out["acc"]["H0"], out["acc"]["C3p"]
        out["gate1_pass"] = bool(acc_h0 >= acc_3p - 0.10)
        out["gate2_pass"] = bool(loops["H0"] <= loops["C0"] + 0.02 * len(normal))
        out_path = a.out or f"{ROOT}/r2/results/r_h0.json"
        json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=1)
        print(json.dumps({k: v for k, v in out.items() if k != "per_point"}, ensure_ascii=False, indent=1))
        print("written", out_path)


def pad_stack(ts, n):
    out = torch.zeros(len(ts), n, ts[0].shape[-1], dtype=ts[0].dtype, device=ts[0].device)
    for i, t in enumerate(ts):
        out[i, :t.shape[0]] = t
    return out


if __name__ == "__main__":
    main()
