"""V5 · R5 摘要压缩单臂（GOAL_R5 / PREREG_R5）：B0 / C0 / Rtxt k5（R4 定选原样）+ **Rsum / Rsummm（新）**。

R5 唯一新臂 R-sum：检索链完全不动（bge-m3 K=50 → v2-m3 → k=5，插位=当前问题紧前），
新增一步压缩——把 5 轮原文用本地 Qwen3-8B Instruct（no-thinking，**同一实例**；greedy() 入口
即关 LoRA ⇒ 压缩器是纯 Instruct 前向）压成 ≤lim token 摘要，以单条参考消息插入
（R-fact/R-txt-wrap 同款形态；R3 已证形态不是干扰源，正好隔离压缩变量）。
Rsummm：错配索引（id 移位 +1）+ 压缩，护栏用。
逐点记录：n_tok_raw（5 轮原文 token）/ n_tok_sum（摘要 token）/ comp_ms（压缩前向耗时，P5 用）。
评分：R3/R4 同款 score3（r5/data/probe_bank_r5.json，与 r4 同规）。

用法:
  v1_eval_r5.py --gpu 0 --conds Rsum --K 50 --k 5 --lim 80 --data r4/data/val_r4_long.jsonl --limit 4 --tag _smoke
"""
import argparse, collections, json, math, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, AutoModelForSequenceClassification

sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
from h1_train import (LoRALinear, install_lora, make_cache, write_seg, render, win_msgs,
                      load_dialogs)
from h2_eval import greedy, rep_score, probe_points, prefix_msgs, depth_bucket

ROOT = "/cache/zhangjing/samantha"
MP = "/cache/zhangjing/models/Qwen3-8B"
BGE = "/cache/zhangjing/models/bge-m3"
RRK = "/cache/zhangjing/models/bge-reranker-v2-m3"
CKPT = f"{ROOT}/r2/runs/h0/ckpt.pt"


def score3(reply, pr, bank):
    """R3 评分器（PREREG_R3 §1）：implicit_food / implicit_other / direct（含 update）。
    兼容 v3 数据（implicit 全为 food → 走 implicit_food 分支）。"""
    if pr["style"] == "implicit":
        if pr.get("field", "food") == "food":
            ok = (not any(x in reply for x in pr["avoid"])) and \
                 any(x in reply for x in bank["food_words"])
            return int(ok)
        # implicit_other（R3 扩展：hobby/trip，对=含 expect 任一，幻觉池同 direct）
        hit = any(x in reply for x in pr["expect"])
        if not hit:
            return 0
        pool = bank["pools"].get(pr.get("pool_key", ""), [])
        return 0 if [x for x in pool if x not in pr["expect"] and x in reply] else 1
    hit = any(x in reply for x in pr["expect"])
    if not hit:
        return 0
    pool = bank["pools"].get(pr.get("pool_key", ""), [])
    return 0 if [x for x in pool if x not in pr["expect"] and x in reply] else 1


def gold_turn_of(d, pr):
    """gold turn：R3 数据 probe 自带；v3 val 数据查 facts。"""
    if "gold_turn" in pr:
        return pr["gold_turn"]
    for fc in d["facts"]:
        if fc["fid"] == pr["fid"]:
            return fc["turn"]
    return -1


# ---------------- 检索组件（bge-m3 + reranker，transformers 原生加载） ----------------
class Retriever:
    def __init__(self, gpu, rrk=None, rrk_type="seqcls"):
        self.tok = AutoTokenizer.from_pretrained(BGE)
        self.enc = AutoModel.from_pretrained(BGE, dtype=torch.float16,
                                              device_map={"": gpu}).eval()
        self.rrk_type = rrk_type
        rrk_path = rrk or RRK
        if rrk_type == "gemma":
            # A2：bge-reranker-v2-gemma（Gemma-2b CausalLM）。打分口径实证（r4/runs/a2_smoke）：
            # 单串 "Query: q Document: d Relevant:" + 末位 yes−no logit，左 padding 批处理。
            self.rtok = AutoTokenizer.from_pretrained(rrk_path)
            self.rtok.padding_side = "left"
            self.rr = AutoModelForCausalLM.from_pretrained(
                rrk_path, dtype=torch.float16, device_map={"": gpu}).eval()
            self.yes_ids = [self.rtok.encode(t, add_special_tokens=False)[0]
                            for t in ("Yes", "yes", " Yes")]
            self.no_ids = [self.rtok.encode(t, add_special_tokens=False)[0]
                           for t in ("No", "no", " No")]
        else:
            self.rtok = AutoTokenizer.from_pretrained(rrk_path)
            self.rr = AutoModelForSequenceClassification.from_pretrained(
                rrk_path, dtype=torch.float16, device_map={"": gpu}).eval()

    @torch.no_grad()
    def embed(self, texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            e = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=512,
                         return_tensors="pt").to(self.enc.device)
            h = self.enc(**e).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h.float(), dim=-1))
        return torch.cat(out) if out else torch.zeros(0, 1024)

    @torch.no_grad()
    def rerank(self, query, cands, bs=64):
        """返回按 reranker 分数降序排列的候选索引。"""
        if not cands:
            return []
        return self.rerank_scores(query, cands, bs).argsort(descending=True).tolist()

    @torch.no_grad()
    def rerank_scores(self, query, cands, bs=64):
        """返回每个候选的 reranker 原始分（tensor，与候选同序）。"""
        scores = []
        if self.rrk_type == "gemma":
            bs = min(bs, 16)  # CausalLM 全序列 logits 巨大；且与 8B 主模型同卡，压批
            for i in range(0, len(cands), bs):
                s = [f"Query: {query} Document: {c} Relevant:" for c in cands[i:i + bs]]
                e = self.rtok(s, padding=True, truncation=True, max_length=512,
                              return_tensors="pt").to(self.rr.device)
                # 左 padding → -1 为真实末位；logits_to_keep=1 只算末位（省 [B,L,256k] 显存）
                lg = self.rr(**e, logits_to_keep=1).logits[:, -1].float()
                scores.append(lg[:, self.yes_ids].mean(1) - lg[:, self.no_ids].mean(1))
            return torch.cat(scores).cpu() if scores else torch.zeros(0)
        for i in range(0, len(cands), bs):
            e = self.rtok([[query, c] for c in cands[i:i + bs]], padding=True, truncation=True,
                          max_length=512, return_tensors="pt").to(self.rr.device)
            scores.append(self.rr(**e).logits.view(-1).float().cpu())
        return torch.cat(scores) if scores else torch.zeros(0)


def chunk_turn_text(tok, d, t):
    """检索单位：整轮原文（user+assistant，渲染前缀常量与写入步一致）。"""
    tr = d["turns"][t]
    return f"用户：{tr['user']}\nSamantha：{tr['assistant']}"


def split_sents(txt):
    """中文分句（。！？；\n），保留非空句。"""
    out, cur = [], ""
    for ch in txt:
        cur += ch
        if ch in "。！？；\n":
            if cur.strip():
                out.append(cur.strip())
            cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def build_index(rt, tok, d, up_to, chunk="turn"):
    """轮 0..up_to-1 的 chunk 索引（'每轮结束后写进'）。返回 (texts, turns, embs)。
    chunk='sent'：检索单元 = 轮内句子（命中后按轮去重插整轮）。"""
    if chunk == "sent":
        texts, turns = [], []
        for t in range(up_to):
            for s in split_sents(chunk_turn_text(tok, d, t)):
                texts.append(s)
                turns.append(t)
        return texts, turns, rt.embed(texts)
    texts = [chunk_turn_text(tok, d, t) for t in range(up_to)]
    return texts, list(range(up_to)), rt.embed(texts)


def retrieve(rt, query, texts, turns, embs, K, k, exclude_turns=()):
    """embedding 召回 top-K → rerank → top-k。返回按 rerank 分数降序的 (turn, text)。"""
    cand = [(i, t) for i, t in enumerate(turns) if t not in exclude_turns]
    if not cand:
        return []
    idx = [i for i, _ in cand]
    sims = embs[idx] @ rt.embed([query])[0]
    topK = sorted(range(len(cand)), key=lambda j: -sims[j])[:K]
    sel = [cand[j] for j in topK]
    rr_idx = rt.rerank(query, [texts[i] for i, _ in sel])
    return [(sel[j][1], texts[sel[j][0]]) for j in rr_idx[:k]]


def retrieve_prf(rt, query, texts, turns, embs, K, k):
    """A3：PRF 查询扩展（关键词扩展的实现形态）。

    首轮用原 query 召回 top-1 轮文本，拼进 query 重召回（改召回池），
    rerank 仍用原 query（扩展词只影响 embedding 侧）。确定性、零 LLM 调用。
    """
    cand = list(range(len(texts)))
    if not cand:
        return []
    sims0 = embs[cand] @ rt.embed([query])[0]
    top1 = texts[cand[int(sims0.argmax())]]
    q_exp = query + "\n" + top1[:200]
    sims = embs[cand] @ rt.embed([q_exp])[0]
    topK = sorted(cand, key=lambda j: -float(sims[j]))[:K]
    rr_idx = rt.rerank(query, [texts[j] for j in topK])
    return [(turns[j], texts[j]) for j in [topK[i] for i in rr_idx[:k]]]


def retrieve_gated(rt, query, texts, turns, embs, K, k, tau):
    """门控检索（R32 三.2，待顾问确认 Q22）：rerank top1 分数 < τ 时不插任何轮（无关问题
    不干扰常数槽）；过阈则插 top-k。k 可放宽（门控下无关插入已被滤掉）。"""
    if not turns:
        return []
    sims = embs @ rt.embed([query])[0]
    topK = sorted(range(len(turns)), key=lambda j: -sims[j])[:K]
    sc = rt.rerank_scores(query, [texts[j] for j in topK])   # 原始分（旧版误用 argsort 索引）
    order = sorted(range(len(topK)), key=lambda j: -float(sc[j]))[:k]
    if float(sc[order[0]]) < tau:
        return []
    return [(turns[topK[j]], texts[topK[j]]) for j in order]


def pair_of(d, t):
    tr = d["turns"][t]
    return [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]


# ---------------- R-sum 压缩器（GOAL_R5 §1；提示词版本冻结于 PREREG_R5 §2/修订 2） ----------------
SUM_SYS = {
    # v1（PREREG §2）：概括式——val 上把闲聊噪声断言化成现在时事实，盖过 mem 槽（Q23 机制核查）
    "v1": ("你是通话记录压缩器。把给定的通话记录压缩成一段简短摘要，只保留与当前问题可能相关的事实"
           "（人物、时间、数值、偏好、改口或更新），丢掉寒暄和无关内容。直接输出摘要正文，不要解释、不要标题。"),
    # v2（PREREG 修订 2，R50 追认）：转写式——只转写明说的事、保留时间与不确定语气、禁身份推断概括
    "v2": ("你是通话记录压缩器。把通话记录压缩成简短要点，逐条转述，只保留与当前问题可能相关的内容。"
           "规则：只转写原文明说的事，不得推断、补全或概括出职业、住址等身份结论；保留原文的时间与不确定语气"
           "（如「最近」「之前提过」「在考虑」），不得改写成现在时的确定事实；丢掉寒暄与冗余。"
           "直接输出要点，不要解释、不要标题。"),
    # v2lit（PREREG 修订 2 续，R50 裁定一）：摘录式下界臂——断言强度=0，逐字摘 2–3 句标轮次
    "v2lit": ("你是通话记录摘录器。不要概括、不要改写。从通话记录里逐字摘出与当前问题最相关的 2–3 个短句，"
              "每条前面标注轮次号，原文措辞一字不动。没有相关内容就输出「无」。"),
}


def compress(model, tok, q, hits, lim, sump="v1"):
    """检索到的 k 轮 → ≤lim token 摘要（Qwen3-8B Instruct no-thinking，greedy 即关 LoRA）。
    返回 (摘要, n_tok_sum, n_tok_raw)：token 用底座 tokenizer、add_special_tokens=False 计。"""
    lines = "\n".join(f"- {tx}" for _, tx in hits)
    n_raw = len(tok(lines, add_special_tokens=False).input_ids)
    msgs = [{"role": "system", "content": SUM_SYS[sump]},
            {"role": "user", "content": f"【当前问题】{q}\n【通话记录】\n{lines}"}]
    ids = torch.tensor([tok(render(tok, msgs), add_special_tokens=False).input_ids], device=model.device)
    s = greedy(model, tok, ids, max_new=lim).strip()
    return s, len(tok(s, add_special_tokens=False).input_ids), n_raw


def sum_ref_msg(summ):
    """R-sum 插入形态（PREREG_R5 §2）：单条 user 侧参考消息，当前问题紧前。"""
    return [{"role": "user", "content": f"（之前通话里你记下的要点，供参考）\n{summ}"}] if summ else []


# ---------------- R-rep：表征 key 的 KV 检索（GOAL_R3 §2，repRAG"表征 key"一半） ----------------
from h1_train import turn_seg_text
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class RepStore:
    """每对话一个：轮 0..t-2 的 KV 块 + 中间层 hidden key。
    块 = 一轮 (user+assistant) 的 KV，预前向 past=None、位置 0..len-1（保块内相对位置、
    无外部上下文）；K 逆旋转存基准 K_0，读出时按新位置（mem 之后）重旋转——不 prefill。
    KV 存 CPU fp16（PREREG_R3 §4.4：索引放 CPU，检索到的块才搬 GPU）。"""

    def __init__(self, model, tok, layer):
        self.model, self.tok, self.layer = model, tok, layer
        self.blocks = []          # dict(turn, len, k0_cpu [L,1,nkv,len,hd], v_cpu, key_vec)

    @torch.no_grad()
    def add(self, text, turn):
        ids = torch.tensor([self.tok(text, add_special_tokens=False).input_ids],
                           device=self.model.device)
        n = ids.shape[1]
        pos = torch.arange(n, device=ids.device).unsqueeze(0)
        LoRALinear.enabled = False
        o = self.model.model(input_ids=ids, position_ids=pos, use_cache=True,
                             output_hidden_states=True)
        pc = o.past_key_values
        L = len(pc.layers)
        rotary = self.model.model.rotary_emb
        cos_o, sin_o = rotary(torch.zeros(1, 1, device=ids.device, dtype=torch.bfloat16), pos)
        ks, vs = [], []
        for l in range(L):
            k = pc.layers[l].keys          # [1,nkv,n,hd]，已按 pos 旋转
            v = pc.layers[l].values
            k2 = k.reshape(1, -1, n, k.shape[-1])
            _, k0 = apply_rotary_pos_emb(k2, k2, cos_o, -sin_o)  # 逆旋转到基准
            ks.append(k0.reshape(k.shape))
            vs.append(v)
        self.blocks.append(dict(turn=turn, len=n, k0=torch.stack(ks).to("cpu", torch.float16),
                                v=torch.stack(vs).to("cpu", torch.float16),
                                key_vec=o.hidden_states[self.layer].float().mean(1)[0].cpu()))

    @torch.no_grad()
    def query_vec(self, text):
        ids = torch.tensor([self.tok(text, add_special_tokens=False).input_ids],
                           device=self.model.device)
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        LoRALinear.enabled = False
        o = self.model.model(input_ids=ids, position_ids=pos, use_cache=False,
                             output_hidden_states=True)
        return o.hidden_states[self.layer].float().mean(1)[0]

    def retrieve(self, q_vec, k, exclude_turns):
        cand = [b for b in self.blocks if b["turn"] not in exclude_turns]
        if not cand:
            return []
        sims = torch.stack([b["key_vec"] @ q_vec.cpu() for b in cand])
        top = sims.argsort(descending=True)[:k]
        return [cand[i] for i in top.tolist()]


@torch.no_grad()
def make_rep_past(model, prefix_past, blocks_sel):
    """任意前缀 past（mem 或 mem+短窗轮，KV 已按位置旋转）+ 选中块（按 turn 时间序续拼，
    K_0 重旋转到续接位置）→ past。R32 裁定：块插位对齐 R-goldC（当前问题紧前），
    前缀 = mem + 短窗轮。"""
    L = len(prefix_past.layers)
    pk = torch.stack([l.keys for l in prefix_past.layers])    # [L,1,nkv,S,hd]
    pv = torch.stack([l.values for l in prefix_past.layers])
    rotary = model.model.rotary_emb
    device = pk.device
    keys, values = [pk], [pv]
    off = pk.shape[3]
    stub = torch.zeros(1, 1, device=device, dtype=torch.bfloat16)
    for b in sorted(blocks_sel, key=lambda x: x["turn"]):
        n = b["len"]
        new_pos = torch.arange(off, off + n, device=device).unsqueeze(0)
        cos_n, sin_n = rotary(stub, new_pos)
        k = b["k0"].to(device)  # [L,1,nkv,n,hd] fp16→搬 GPU
        L_, _, nkv, _, hd = k.shape
        k2 = k.reshape(1, L_ * nkv, n, hd).float()
        _, k2r = apply_rotary_pos_emb(k2, k2, cos_n, sin_n)
        keys.append(k2r.reshape(L_, 1, nkv, n, hd).to(pk.dtype))
        values.append(b["v"].to(device, pv.dtype))
        off += n
    return make_cache(model, torch.cat(keys, 3), torch.cat(values, 3))


# ---------------- 主循环 ----------------
@torch.no_grad()
def sweep(model, tok, ds, wemb, bank, conds, a, out_prefix):
    probes = []
    for did in sorted(ds):
        probes += probe_points(ds[did])
    print(f"probes {len(probes)} conds {conds}", flush=True)
    rt = None
    if any(c.startswith(("Rtxt", "Rfact", "Rmm", "Rsum")) for c in conds):
        rt = Retriever(a.gpu, rrk=a.rrk or None, rrk_type=a.rrk_type)
    rfact_cache = {}
    if any(c == "Rfact" for c in conds):
        rfact_cache = json.load(open(a.rfacts))
    mm_ds = None
    if any(c in ("Rmm", "Rrepmm", "Rsummm") for c in conds):  # 错配索引：按 id 升序循环移位 +1（PREREG_R3 §2）
        ids = sorted(ds)
        mm_ds = {ids[(i + 1) % len(ids)]: ds[ids[i]] for i in range(len(ids))}
    rep_cache = {}   # R-rep 对话级块库缓存（probes 按 did 排序 → 命中）
    if any(c in ("Rrep", "Rrepmm") for c in conds):
        rep_cache = dict(store=None, did=None, store2=None, did2=None)

    for cond in conds:
        t0 = time.time()
        rows = []
        for i, p in enumerate(probes):
            d = ds[p["did"]]
            t = p["turn"]
            pr = p["probe"]
            if cond == "C0":
                msgs = prefix_msgs(d, t, p["q"])
                past = None
                g = greedy(model, tok, torch.tensor(
                    [tok(render(tok, msgs), add_special_tokens=False).input_ids], device=model.device))
            else:
                sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids],
                                        device=model.device)
                mem_k, mem_v = write_seg(model, sys_ids, wemb)
                if cond == "B0":
                    msgs = win_msgs(d, t)
                elif cond == "Rgold":
                    gt = gold_turn_of(d, pr)
                    # profile 的答案在 system（mem 槽已承载）→ 退化为 B0（无插入）
                    msgs = (pair_of(d, gt) + win_msgs(d, t)) if gt >= 0 else win_msgs(d, t)
                elif cond == "RgoldC":
                    # A/B（ASK Q21 附带实验，待顾问确认）：gold 轮插在当前问题紧前
                    # （而非 mem 后短窗前），验证插位对读出的影响。
                    gt = gold_turn_of(d, pr)
                    if gt >= 0:
                        wm = win_msgs(d, t)
                        msgs = wm[:-1] + pair_of(d, gt) + [wm[-1]]
                    else:
                        msgs = win_msgs(d, t)
                elif cond == "Rtxt":
                    texts, turns, embs = build_index(rt, tok, d, up_to=t - 1, chunk=a.chunk)  # 排除短窗（t-1 轮）
                    hits = (retrieve_prf(rt, p["q"], texts, turns, embs, a.K, a.k) if a.prf
                            else retrieve(rt, p["q"], texts, turns, embs, a.K, a.k,
                                          exclude_turns=()))  # up_to 已排除
                    if a.chunk == "sent":   # 句级命中 → 按轮去重（时间序）插整轮
                        seen_t = set()
                        hits = [(tn, tx) for tn, tx in hits if not (tn in seen_t or seen_t.add(tn))]
                    wm = win_msgs(d, t)
                    # R32 裁定：检索内容插当前问题紧前（对齐 R-goldC 插位）
                    msgs = wm[:-1] + [m for turn, _ in hits for m in pair_of(d, turn)] + [wm[-1]]
                elif cond == "Rsum":
                    # R5 唯一新臂：检索同 Rtxt（K/k/插位不动），5 轮原文 → 压缩 → 单条参考消息
                    texts, turns, embs = build_index(rt, tok, d, up_to=t - 1, chunk=a.chunk)
                    hits = retrieve(rt, p["q"], texts, turns, embs, a.K, a.k)
                    tsc = time.time()
                    summ, n_sum, n_raw = (compress(model, tok, p["q"], hits, a.lim, a.sump) if hits
                                          else ("", 0, 0))
                    comp_ms = (time.time() - tsc) * 1000
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + sum_ref_msg(summ) + [wm[-1]]
                elif cond == "Rsummm":
                    # R-sum 的错配索引变体：索引换 id 移位 +1 的对话，压缩后插回本对话（护栏）
                    m = mm_ds[p["did"]]
                    texts, turns, embs = build_index(rt, tok, m, up_to=min(len(m["turns"]), t - 1),
                                                     chunk=a.chunk)
                    hits = retrieve(rt, p["q"], texts, turns, embs, a.K, a.k)
                    tsc = time.time()
                    summ, n_sum, n_raw = (compress(model, tok, p["q"], hits, a.lim, a.sump) if hits
                                          else ("", 0, 0))
                    comp_ms = (time.time() - tsc) * 1000
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + sum_ref_msg(summ) + [wm[-1]]
                elif cond == "Rtxtgate":
                    texts, turns, embs = build_index(rt, tok, d, up_to=t - 1, chunk=a.chunk)
                    hits = retrieve_gated(rt, p["q"], texts, turns, embs, a.K, a.k, a.gate)
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + [m for turn, _ in hits for m in pair_of(d, turn)] + [wm[-1]]
                elif cond == "Rtxtwrap":
                    # 插入形态消融（REPORT §4 门控追加节的姊妹假说）：检索整轮原文，
                    # 但包成单条「参考」消息（对齐 R-fact 的无损插法）而非多轮对话对——
                    # 检验 profile 干扰来自「插入形态」还是「插入内容」。
                    texts, turns, embs = build_index(rt, tok, d, up_to=t - 1, chunk=a.chunk)
                    hits = retrieve(rt, p["q"], texts, turns, embs, a.K, a.k)
                    wtxt = "\n".join(f"- {tx}" for _, tx in hits)
                    wrap_msg = [{"role": "user",
                                 "content": f"（之前通话里你记下的对话记录，供参考）\n{wtxt}"}] if wtxt else []
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + wrap_msg + [wm[-1]]
                elif cond == "Rfact":
                    facts = rfact_cache[str(d["id"])]
                    cov = {}
                    for f in sorted(facts, key=lambda x: x["turn"]):
                        cov[f["key"]] = f  # 同 key 新值覆盖旧值（写入侧覆盖）
                    cands = [f for f in cov.values() if f["turn"] < t - 1]
                    texts = [f"{f['key']}：{f['value']}" for f in cands]
                    hits = retrieve(rt, p["q"], texts, [f["turn"] for f in cands],
                                    rt.embed(texts), a.K, a.k) if cands else []
                    seen_t = set()   # 同轮多事实 → 按轮去重（保留 rerank 高分）
                    hits = [(tn, tx) for tn, tx in hits if not (tn in seen_t or seen_t.add(tn))]
                    ftxt = "\n".join(f"- {txt}" for _, txt in hits)
                    fact_msg = [{"role": "user", "content":
                                 f"（之前通话里你记下的用户事实，供参考）\n{ftxt}"}] if ftxt else []
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + fact_msg + [wm[-1]]   # 插位对齐 R-goldC（R32）
                elif cond == "Rrep":
                    if rep_cache["did"] != p["did"]:  # 块库：轮 0..t-2（排除短窗）
                        store = RepStore(model, tok, a.rlayer)
                        for tt in range(t - 1):
                            store.add(turn_seg_text(tok, d, tt), tt)
                        rep_cache.update(store=store, did=p["did"])
                    store = rep_cache["store"]
                    # 块库建到当前探针的 t-1；更早探针轮次不足时补建（同对话探针按 turn 降序不保证）
                    while len(store.blocks) < t - 1:
                        store.add(turn_seg_text(tok, d, len(store.blocks)), len(store.blocks))
                    q_vec = store.query_vec(p["q"])
                    blocks_sel = store.retrieve(q_vec, a.k, exclude_turns=())
                    hits = [(b["turn"], f"KV@{b['turn']}") for b in blocks_sel]
                    # 插位对齐 R-goldC（R32）：块拼在 短窗轮 之后、当前问题 之前——
                    # 前向窗轮（带 mem past）→ 块续拼 → 前向当前问题
                    wm = win_msgs(d, t)
                    full = render(tok, wm)
                    c0 = full.rindex(wm[-1]["content"])
                    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
                    s = next(i for i, (a_, b_) in enumerate(enc.offset_mapping) if b_ > c0)
                    w_past = model(input_ids=torch.tensor([enc.input_ids[:s]], device=model.device),
                                   past_key_values=make_cache(model, mem_k, mem_v),
                                   use_cache=True).past_key_values
                    past = make_rep_past(model, w_past, blocks_sel)
                    g = greedy(model, tok, torch.tensor([enc.input_ids[s:]], device=model.device),
                               past=past)
                elif cond == "Rrepmm":
                    # R-mm 的 R-rep 变体（GOAL_R3 §2「R-txt 与 R-rep 各做一份」；验收退回 P2
                    # 补做，val_r3 上的机制诊断、不进判据）：块库换成别的对话（id 移位 +1，
                    # 同 Rmm），KV 块仍拼进本对话的窗前缀——检验 R-rep 的 mid 增益是否来自
                    # 检索（错配后应塌回 B0 水平，否则增益来自短窗或问句本身）。
                    m = mm_ds[p["did"]]
                    n_mm = min(len(m["turns"]), t - 1)
                    if rep_cache["did2"] != p["did"]:
                        store = RepStore(model, tok, a.rlayer)
                        for tt in range(n_mm):
                            store.add(turn_seg_text(tok, m, tt), tt)
                        rep_cache.update(store2=store, did2=p["did"])
                    store = rep_cache["store2"]
                    while len(store.blocks) < n_mm:
                        store.add(turn_seg_text(tok, m, len(store.blocks)), len(store.blocks))
                    q_vec = store.query_vec(p["q"])
                    blocks_sel = store.retrieve(q_vec, a.k, exclude_turns=())
                    hits = [(b["turn"], f"KV@{b['turn']}") for b in blocks_sel]
                    wm = win_msgs(d, t)
                    full = render(tok, wm)
                    c0 = full.rindex(wm[-1]["content"])
                    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
                    s = next(i for i, (a_, b_) in enumerate(enc.offset_mapping) if b_ > c0)
                    w_past = model(input_ids=torch.tensor([enc.input_ids[:s]], device=model.device),
                                   past_key_values=make_cache(model, mem_k, mem_v),
                                   use_cache=True).past_key_values
                    past = make_rep_past(model, w_past, blocks_sel)
                    g = greedy(model, tok, torch.tensor([enc.input_ids[s:]], device=model.device),
                               past=past)
                elif cond == "Rmm":
                    m = mm_ds[p["did"]]  # 别的对话的索引（轮数与 R-txt 同构，截到该对话长度）
                    texts, turns, embs = build_index(rt, tok, m, up_to=min(len(m["turns"]), t - 1),
                                                     chunk=a.chunk)
                    hits = retrieve(rt, p["q"], texts, turns, embs, a.K, a.k)
                    if a.chunk == "sent":
                        seen_t = set()
                        hits = [(tn, tx) for tn, tx in hits if not (tn in seen_t or seen_t.add(tn))]
                    wm = win_msgs(d, t)
                    msgs = wm[:-1] + [m_ for turn, _ in hits for m_ in pair_of(m, turn)] + [wm[-1]]  # R32 插位
                else:
                    raise ValueError(cond)
                if cond not in ("Rrep", "Rrepmm"):  # Rrep/Rrepmm 的 past 已含检索块、g 已在其分支内生成
                    past = make_cache(model, mem_k, mem_v)
                    g = greedy(model, tok, torch.tensor(
                        [tok(render(tok, msgs), add_special_tokens=False).input_ids], device=model.device),
                        past=past)
            rec = dict(did=p["did"], turn=t, q=p["q"], cls=pr["cls"], style=pr["style"],
                       depth=depth_bucket(t), reply=g, sc=score3(g, pr, bank))
            if cond == "Rgold":
                rec["gold_turn"] = gold_turn_of(d, pr)
            if cond in ("Rtxt", "Rfact", "Rrep", "Rtxtgate", "Rtxtwrap", "Rrepmm", "Rsum", "Rsummm"):
                rec["retrieved_turns"] = [turn for turn, _ in hits]
                gt = gold_turn_of(d, pr)
                if gt >= 0 and cond not in ("Rrepmm", "Rsummm"):  # 错配变体的 turn 属于别的对话，recall 无意义
                    rec["recall"] = int(gt in rec["retrieved_turns"])
            if cond in ("Rsum", "Rsummm"):   # R5 机制变量：插入 token 数与压缩前向耗时
                rec.update(n_tok_raw=n_raw, n_tok_sum=n_sum, comp_ms=round(comp_ms, 1),
                           summ=summ)
            rows.append(rec)
            if i % 100 == 0:
                print(f"{cond} {i}/{len(probes)} acc {sum(r['sc'] for r in rows)/(i+1):.3f} "
                      f"{(time.time()-t0)/60:.1f}min", flush=True)
        # 汇总（cls × style；R-txt 加 recall@k）
        agg = dict(cond=cond, created=time.strftime("%F %T"), n=len(rows),
                   acc=sum(r["sc"] for r in rows) / max(1, len(rows)))
        for key in ("cls", "style", "depth"):
            for v in sorted({r[key] for r in rows}):
                sel = [r for r in rows if r[key] == v]
                agg[f"{key}={v}"] = sum(r["sc"] for r in sel) / max(1, len(sel))
                agg[f"n_{key}={v}"] = len(sel)
        for c in ("profile", "mid", "update"):
            for s in ("direct", "implicit"):
                sel = [r for r in rows if r["cls"] == c and r["style"] == s]
                if sel:
                    agg[f"{c}/{s}"] = sum(r["sc"] for r in sel) / len(sel)
        if cond in ("Rtxt", "Rfact", "Rrep", "Rtxtgate", "Rtxtwrap", "Rsum") and any("recall" in r for r in rows):
            rs = [r["recall"] for r in rows if "recall" in r]
            agg["recall_at_k"] = sum(rs) / len(rs)
        if cond in ("Rsum", "Rsummm"):   # 判据 3：插入量与压缩率（含未压缩原文对照）
            rs = [r for r in rows if r["n_tok_raw"] > 0]
            if rs:
                agg["n_tok_raw_mean"] = sum(r["n_tok_raw"] for r in rs) / len(rs)
                agg["n_tok_sum_mean"] = sum(r["n_tok_sum"] for r in rs) / len(rs)
                agg["compress_ratio"] = agg["n_tok_sum_mean"] / agg["n_tok_raw_mean"]
                agg["comp_ms_mean"] = sum(r["comp_ms"] for r in rs) / len(rs)
        path = f"{out_prefix}_{cond}{a.tag}.json"
        json.dump(dict(agg, K=a.K, k=a.k, chunk=a.chunk, rlayer=a.rlayer, lim=getattr(a, "lim", 0),
                       rrk=a.rrk or RRK, rrk_type=a.rrk_type, prf=int(a.prf), sump=a.sump, per_point=rows),
                  open(path, "w"), ensure_ascii=False)
        print(f"written {path} acc={agg['acc']:.4f} ({(time.time()-t0)/60:.1f}min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data", default=f"{ROOT}/r2/data/v3_val.jsonl")
    ap.add_argument("--conds", default="B0,Rgold,Rtxt")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--lim", type=int, default=80, help="R-sum 压缩输出限长（token；V3 扫 40/80/160）")
    ap.add_argument("--sump", default="v1", choices=["v1", "v2", "v2lit"],
                    help="压缩提示词版本（v1=概括式 PREREG §2；v2=转写式 PREREG 修订 2；v2lit=摘录式下界臂 R50 裁定一）")
    ap.add_argument("--chunk", default="turn", choices=["turn", "sent"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rfacts", default=f"{ROOT}/r4/runs/facts_val.json")
    ap.add_argument("--rlayer", type=int, default=16, help="R-rep 表征 key 的层号（val 选型 8/16/24）")
    ap.add_argument("--rrk", default="", help="reranker 模型路径（默认 RRK=bge-reranker-v2-m3）")
    ap.add_argument("--rrk_type", default="seqcls", choices=["seqcls", "gemma"],
                    help="A2：gemma 版 CausalLM 打分口径（r4/runs/a2_smoke 实证）")
    ap.add_argument("--prf", action="store_true",
                    help="A3：PRF 查询扩展（top-1 轮文本扩展 query 重召回；rerank 用原 query）")
    ap.add_argument("--gate", type=float, default=0.0, help="Rtxtgate：rerank top1 分数阈值（低于则不插）")
    ap.add_argument("--out_prefix", default=f"{ROOT}/r5/results/r_v1",
                    help="输出前缀（H5 用 r5/results；test_r5 只读一次）")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ds = load_dialogs([a.data])
    if a.limit:
        ds = {k: ds[k] for k in sorted(ds)[:a.limit]}
    print(f"V1: {len(ds)} dialogs, conds {a.conds}, K={a.K} k={a.k}", flush=True)
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                  device_map={"": a.gpu}).eval()
    ck = torch.load(CKPT, map_location="cpu")
    install_lora(model, ck["lora_r"])
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data.copy_(ck["lora"][n].to(p.dtype))
    wemb = torch.nn.Parameter(ck["wtok"]).to(model.device).to(torch.bfloat16).unsqueeze(0)
    print(f"h0 ckpt loaded M={ck['M']}", flush=True)
    bank = json.load(open(f"{ROOT}/r5/data/probe_bank_r5.json"))  # R3 评分器（兼容 v3 数据）
    conds = a.conds.split(",")
    sweep(model, tok, ds, wemb, bank, conds, a, a.out_prefix)


if __name__ == "__main__":
    main()
