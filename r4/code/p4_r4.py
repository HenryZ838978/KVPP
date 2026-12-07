"""R4 P4：检索上关键路径后的「不卡」实测（GOAL_R4 §4 / PREREG_R4 §3）。

移植自 r3/code/p3_r3.py（口径不变）：B0 形态（mem + 短窗 + 流式块 KV，CH=5 ≈ 200ms ASR 块）
之上加 Rtxt 检索，critpath / partial 两口径配对。R4 变更：数据用 val_r4_long（R4 同分布）；
深度扫档 d5/d30/d80/d130/d199（判据 4「不随深度增长」）；新增 C0-cache 参照行
（全前缀 KV 已缓存、仅问题前向的首 token——判据 4 的 ≤78ms 同卡实测口径）。

沿用 R2 p3_stream 口径（B0 形态：mem + 短窗 + 流式块 KV，CH=5 token ≈ 200ms ASR 块），
在 B0 之上加 R-* 检索，两口径配对测量：
  critpath = 检索放在关键路径：说完后 embed(query)→召回→rerank→拼 prompt→首 token（全部计时）；
  partial  = partial ASR 上提前检索：说话期间每 PB 块用 partial 文本做一次检索（计时但藏进块预算），
             说完后直接用最后一次检索结果 → 拼 prompt → 首 token。
组件耗时分项：embed_ms / rerank_ms / (Rrep: qfwd_ms + assemble_ms)。索引内存随轮数报。
写入侧（另测）：R-txt 建索引（每轮 embed）与 R-fact 抽取 vs 本轮 TTS（4 字/s）。

用法: $PY -I r4/code/p4_r4.py --gpu 0 --conds Rtxt --K 50 --k 10 --out r4/results/r_p4_r4_k10.json
"""
import argparse, gc, glob, json, os, sys, time
import torch

sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I 模式下需显式加 r4/code（import v1_eval）
from p3_latency import (LoRALinear, install_lora, make_cache, render, write_seg,
                        sync_time, fwd_last, MP, ROOT)
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, AutoModelForSequenceClassification

R3 = "/cache/zhangjing/samantha"
BGE, RRK = "/cache/zhangjing/models/bge-m3", "/cache/zhangjing/models/bge-reranker-v2-m3"
CH = 5           # 5 token/块 ≈ 200ms ASR 块（R1/R2 同款）
BUDGET_MS = 200.0
PB = 4           # partial 检索周期：每 PB 块做一次提前检索（≈800ms 一次）


def split_inc(tok, user_txt):
    txt = render(tok, [{"role": "user", "content": user_txt}])
    c0 = txt.index(user_txt)
    enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc.input_ids, enc.offset_mapping
    e = max(i for i, (a, b) in enumerate(offs) if a < c0 + len(user_txt)) + 1
    return ids[:e], ids[e:]


def b0_pre_ids(tok, d, t, user_txt):
    w = d["turns"][t - 1]
    full = render(tok, [{"role": "user", "content": w["user"]},
                        {"role": "assistant", "content": w["assistant"]},
                        {"role": "user", "content": user_txt}])
    c0 = full.rindex(user_txt)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc.offset_mapping
    s = next(i for i, (a, b) in enumerate(offs) if b > c0)
    return enc.input_ids[:s]


class Timer:
    def __init__(self):
        self.parts = {}

    def run(self, name, fn):
        dt, out = sync_time(fn, dev_global[0])
        self.parts[name] = self.parts.get(name, 0.0) + 1000 * dt
        return out


dev_global = [0]


class RetrieverLite:
    """时延版检索组件（与 v1_eval.Retriever 同实现，逐项计时）。"""

    def __init__(self, gpu):
        self.tok = AutoTokenizer.from_pretrained(BGE)
        self.enc = AutoModel.from_pretrained(BGE, dtype=torch.float16,
                                              device_map={"": gpu}).eval()
        self.rtok = AutoTokenizer.from_pretrained(RRK)
        self.rr = AutoModelForSequenceClassification.from_pretrained(
            RRK, dtype=torch.float16, device_map={"": gpu}).eval()

    @torch.no_grad()
    def embed(self, texts):
        e = self.tok(list(texts), padding=True, truncation=True, max_length=512,
                     return_tensors="pt").to(self.enc.device)
        return torch.nn.functional.normalize(self.enc(**e).last_hidden_state[:, 0].float(), dim=-1)

    @torch.no_grad()
    def rerank_scores(self, query, cands):
        e = self.rtok([[query, c] for c in cands], padding=True, truncation=True,
                       max_length=512, return_tensors="pt").to(self.rr.device)
        return self.rr(**e).logits.view(-1).float().cpu()


def build_rt_index(rt, tok, d, up_to, tm):
    texts = [f"用户：{tr['user']}\nSamantha：{tr['assistant']}" for tr in d["turns"][:up_to]]
    tm.run("index_embed", lambda: rt.embed(texts))
    return texts, list(range(up_to))


def rt_retrieve(rt, query, texts, turns, embs, K, k, tm):
    sims = embs @ rt.embed([query])[0]
    top = sims.argsort(descending=True)[:K].tolist()
    sel = [turns[i] for i in top]
    sel_txt = [texts[i] for i in top]
    sc = tm.run("rerank", lambda: rt.rerank_scores(query, sel_txt))
    order = sc.argsort(descending=True)[:k].tolist()
    return [sel[i] for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/r2/runs/h0/ckpt.pt")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--conds", default="Rtxt")
    ap.add_argument("--K", type=int, default=50)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rlayer", type=int, default=16)
    ap.add_argument("--depths", default="5,30,80,130,199")
    ap.add_argument("--out", default=f"{R3}/r4/results/r_p4_r4.json")
    a = ap.parse_args()
    dev = a.gpu
    dev_global[0] = dev
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": dev}).eval()
    ck = torch.load(a.ckpt, map_location="cpu")
    M = ck["M"]
    install_lora(model, ck["lora_r"])
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data.copy_(ck["lora"][n].to(p.dtype))
    wemb = torch.nn.Parameter(ck["wtok"]).to(dev).to(torch.bfloat16).unsqueeze(0)
    rt = RetrieverLite(dev)
    print(f"ckpt M={M} CH={CH} budget={BUDGET_MS}ms", flush=True)

    # 数据：val_r4_long（R4 选型集长对话，可重复读；id 段 670000+，无 test 污染）
    D = [json.loads(l) for l in open(f"{ROOT}/r4/data/val_r4_long.jsonl")]
    D = [d for d in D if len(d["turns"]) >= 30]
    big = dict(id=D[0]["id"], system=D[0]["system"], turns=[])
    for d in D:
        big["turns"] += d["turns"]
        if len(big["turns"]) >= 220:
            break
    big["turns"] = big["turns"][:220]
    print(f"long dialogs {len(D)}; big dialog {len(big['turns'])} turns", flush=True)

    with torch.no_grad():
        LoRALinear.enabled = False
        fwd_last(model, torch.tensor([[1]], device=dev))   # 预热

    # 写入侧：R-txt 建索引 / R-fact 抽取（样本轮）vs 本轮 TTS
    w_side = {}
    d0 = D[0]
    tm = Timer()
    build_rt_index(rt, tok, d0, min(60, len(d0["turns"])), tm)
    w_side["rtxt_index_per_turn_ms"] = tm.parts["index_embed"] / min(60, len(d0["turns"]))
    # R-rep：单块 KV 预前向 + 存储
    from v1_eval import RepStore
    store = RepStore(model, tok, 16)
    txt = f"用户：{d0['turns'][5]['user']}\nSamantha：{d0['turns'][5]['assistant']}"
    dt, _ = sync_time(lambda: store.add(txt, 5), dev)
    w_side["rrep_block_store_ms"] = 1000 * dt
    w_side["rrep_index_bytes_per_turn"] = int(store.blocks[0]["k0"].numel() * 2 +
                                              store.blocks[0]["v"].numel() * 2 +
                                              store.blocks[0]["key_vec"].numel() * 4)
    w_side["rtxt_index_bytes_per_turn"] = 1024 * 4   # bge-m3 dense fp32
    w_side["tts_s_per_turn_est"] = 15.75             # R2 口径：4 字/s
    print("write-side:", w_side, flush=True)
    gc.collect(); torch.cuda.empty_cache()
    print(f"[mem] startup alloc={torch.cuda.memory_allocated(dev)/2**30:.2f}GiB", flush=True)

    def full_row(d, t, tag):
        row = dict(tag=tag, did=d["id"], turn=t, conds={})
        user_txt = d["turns"][t]["user"]
        sp_ids, tail_ids = split_inc(tok, user_txt)
        pre_ids = b0_pre_ids(tok, d, t, user_txt)
        sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=dev)
        for cond in a.conds.split(","):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            r = dict()
            tm = Timer()

            def setup():
                mk, mv = write_seg(model, sys_ids, wemb)
                cache = fwd_last(model, torch.tensor([pre_ids], device=dev),
                                 past_key_values=make_cache(model, mk, mv),
                                 use_cache=True).past_key_values
                return mk, mv, cache
            LoRALinear.enabled = True
            mk, mv, cache = setup()
            LoRALinear.enabled = False
            blocks = [sp_ids[i:i + CH] for i in range(0, len(sp_ids), CH)]
            partial_hits = None
            # --- 说话期间：流式块前向（预算计时）+ partial 检索（每 PB 块） ---
            r["block_ms"] = []
            for bi, b in enumerate(blocks):
                def fw(b=b):
                    nonlocal cache
                    o = fwd_last(model, torch.tensor([b], device=dev),
                                 past_key_values=cache, use_cache=True)
                    cache = o.past_key_values
                dtb, _ = sync_time(fw, dev)
                r["block_ms"].append(1000 * dtb)
                if cond == "Rtxt" and (bi + 1) % PB == 0 or (cond == "Rtxt" and bi == len(blocks) - 1):
                    ptxt = tok.decode(sp_ids[:(bi + 1) * CH])
                    idx = tm.run("partial_retrieve", lambda: _rt_once(rt, tok, d, t, ptxt, a.K, a.k))
                    partial_hits = idx
            # --- 说完后：两种口径 ---
            # (1) critpath：从零检索 + 首 token（全部计时）
            def critpath():
                hits = _rt_once(rt, tok, d, t, user_txt, a.K, a.k, tm=tm)
                msgs = _rt_msgs(tok, d, t, user_txt, hits)
                ids = tok(render(tok, msgs), add_special_tokens=False).input_ids
                o = fwd_last(model, torch.tensor([ids], device=dev),
                             past_key_values=make_cache(model, mk, mv), use_cache=True)
                return int(o.logits[0, -1].argmax())
            if cond == "Rtxt":
                dtc, tok1 = sync_time(critpath, dev)
                r["critpath_ttft_ms"] = 1000 * dtc
                r["critpath_first_token"] = tok1
                # (2) partial：用提前检索的结果（不重复检索）+ 首 token
                def partial_tail():
                    msgs = _rt_msgs(tok, d, t, user_txt, partial_hits or [])
                    ids = tok(render(tok, msgs), add_special_tokens=False).input_ids
                    o = fwd_last(model, torch.tensor([ids], device=dev),
                                 past_key_values=make_cache(model, mk, mv), use_cache=True)
                    return int(o.logits[0, -1].argmax())
                dtp, tok2 = sync_time(partial_tail, dev)
                r["partial_ttft_ms"] = 1000 * dtp
                r["partial_first_token"] = tok2
            elif cond == "Rrep":
                r.update(_rrep_row(model, rt, tok, d, t, user_txt, sp_ids, tail_ids,
                                   pre_ids, mk, mv, wemb, a))
            r["parts_ms"] = {**r.get("parts_ms", {}), **tm.parts}   # 保留 _rrep_row 的分项
            r["block_mean_ms"] = sum(r["block_ms"]) / len(r["block_ms"])
            r["block_max_ms"] = max(r["block_ms"])
            r["mem_gib"] = torch.cuda.max_memory_allocated(dev) / 2**30
            row["conds"][cond] = r
        f = row["conds"][a.conds.split(",")[0]]
        print(f"[{tag}] did={d['id']} t={t} L={len(sp_ids)}tk blk_mean={f.get('block_mean_ms', 0):.1f}ms "
              f"critpath={f.get('critpath_ttft_ms', f.get('rrep_critpath_ms'))} "
              f"partial={f.get('partial_ttft_ms', f.get('rrep_partial_ms'))} parts={f.get('parts_ms')}",
              flush=True)
        return row

    def _rt_once(rt, tok, d, t, qtxt, K, k, tm=None):
        texts = [f"用户：{tr['user']}\nSamantha：{tr['assistant']}"
                 for tr in d["turns"][:t - 1]]
        if not texts:
            return []
        if tm is not None:
            embs = tm.run("embed", lambda: rt.embed(texts))
            qe = tm.run("embed", lambda: rt.embed([qtxt]))
        else:
            embs, qe = rt.embed(texts), rt.embed([qtxt])
        sims = embs @ qe[0]
        top = sims.argsort(descending=True)[:K].tolist()
        sel = [texts[i] for i in top]
        sc = rt.rerank_scores(qtxt, sel)
        order = sc.argsort(descending=True)[:k].tolist()
        return [top[i] for i in order]

    def _rt_msgs(tok, d, t, user_txt, hits):
        """R32 插位统一：检索轮插在 短窗轮 之后、当前问题 之前（对齐 v1_eval / R-goldC）。"""
        w = d["turns"][t - 1]
        msgs = [{"role": "user", "content": w["user"]},
                {"role": "assistant", "content": w["assistant"]}]
        for turn in hits:
            tr = d["turns"][turn]
            msgs += [{"role": "user", "content": tr["user"]},
                     {"role": "assistant", "content": tr["assistant"]}]
        msgs += [{"role": "user", "content": user_txt}]
        return msgs

    def _rrep_row(model, rt, tok, d, t, user_txt, sp_ids, tail_ids, pre_ids, mk, mv, wemb, a):
        """R-rep 两口径（新插位，对齐 v1_eval Rrep 分支）：critpath（说完后 qfwd+检索+拼块+问题
        前向）与 partial（提前检索，说完后只拼+前向）。块拼在 窗轮 past 之后、问题 之前。"""
        from v1_eval import make_rep_past
        tm = Timer()
        rlayer = getattr(a, "rlayer", 16)

        def build_blocks():
            s = RepStore(model, tok, rlayer)
            for tt in range(t - 1):
                s.add(f"用户：{d['turns'][tt]['user']}\nSamantha：{d['turns'][tt]['assistant']}", tt)
            return s
        tm.run("store_build", build_blocks)
        store = build_blocks()  # 计时版之外再建一次（cold 时延记录另算）

        # 干净的「mem + 窗轮」past + 问题 ids（与 v1_eval Rrep 分支同法切分）
        def split_prompt():
            full = render(tok, [{"role": "user", "content": d["turns"][t - 1]["user"]},
                                 {"role": "assistant", "content": d["turns"][t - 1]["assistant"]},
                                 {"role": "user", "content": user_txt}])
            c0 = full.rindex(user_txt)
            enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            s_ = next(i for i, (x, y) in enumerate(enc.offset_mapping) if y > c0)
            return enc.input_ids[:s_], enc.input_ids[s_:]
        w_ids, q_ids = split_prompt()
        w_past = fwd_last(model, torch.tensor([w_ids], device=dev),
                          past_key_values=make_cache(model, mk, mv), use_cache=True).past_key_values

        def qvec(txt):
            ids = torch.tensor([tok(txt, add_special_tokens=False).input_ids], device=dev)
            pos = torch.arange(ids.shape[1], device=dev).unsqueeze(0)
            LoRALinear.enabled = False
            o = model.model(input_ids=ids, position_ids=pos, use_cache=False,
                            output_hidden_states=True)
            return o.hidden_states[rlayer].float().mean(1)[0]

        def critpath():
            qv = tm.run("qfwd", lambda: qvec(user_txt))
            sel = store.retrieve(qv, a.k, exclude_turns=())
            past = make_rep_past(model, w_past, sel)
            o = fwd_last(model, torch.tensor([q_ids], device=dev), past_key_values=past, use_cache=True)
            return int(o.logits[0, -1].argmax())
        dtc, tok1 = sync_time(critpath, dev)
        # partial：提前在说完前用 partial 文本拿 qv+检索（计时另记），说完后只拼+前向
        mid = sp_ids[:len(sp_ids) // 2]

        def partial_prep():
            qv = tm.run("qfwd_partial", lambda: qvec(tok.decode(mid)))
            return store.retrieve(qv, a.k, exclude_turns=())
        sel_p = partial_prep()

        def partial_tail():
            past = tm.run("assemble", lambda: make_rep_past(model, w_past, sel_p))
            o = fwd_last(model, torch.tensor([q_ids], device=dev), past_key_values=past, use_cache=True)
            return int(o.logits[0, -1].argmax())
        dtp, tok2 = sync_time(partial_tail, dev)
        return dict(rrep_critpath_ms=1000 * dtc, rrep_partial_ms=1000 * dtp,
                   critpath_first_token=tok1, partial_first_token=tok2,
                   parts_ms=dict(tm.parts))

    def c0_cache_row(d, t, tag):
        """C0-cache 参照（判据 4 口径）：全前缀（system+轮）KV 已缓存，仅问题前向首 token。
        R2 p3_latency.c0_cache 同法；5 次重复取均值（past 每次仅增长问题长度，可忽略）。"""
        user_txt = d["turns"][t]["user"]
        msgs = [{"role": "system", "content": d["system"]}]
        for tr in d["turns"][:t]:
            msgs += [{"role": "user", "content": tr["user"]},
                     {"role": "assistant", "content": tr["assistant"]}]
        pre_ids = tok(render(tok, msgs), add_special_tokens=False).input_ids
        q_ids = tok(render(tok, [{"role": "user", "content": user_txt}]),
                    add_special_tokens=False).input_ids
        LoRALinear.enabled = False
        gc.collect(); torch.cuda.empty_cache()
        print(f"[{tag}] alloc_before_prefill={torch.cuda.memory_allocated(dev)/2**30:.2f}GiB", flush=True)
        try:
            past = None
            for i in range(0, len(pre_ids), 4096):   # 分块 prefill：控深档前向瞬态
                o = fwd_last(model, torch.tensor([pre_ids[i:i + 4096]], device=dev),
                             past_key_values=past, use_cache=True)
                past = o.past_key_values
            print(f"[{tag}] alloc_after_prefill={torch.cuda.memory_allocated(dev)/2**30:.2f}GiB "
                  f"kv_tok={past.get_seq_length()}", flush=True)
            tts = []
            for _ in range(5):
                def fq():
                    o = fwd_last(model, torch.tensor([q_ids], device=dev),
                                  past_key_values=past, use_cache=True)
                    return int(o.logits[0, -1].argmax())
                dt, _tk = sync_time(fq, dev)
                tts.append(1000 * dt)
            print(f"[{tag}] C0-cache ttft_mean={sum(tts)/len(tts):.1f}ms pre_tokens={len(pre_ids)}",
                  flush=True)
            out = dict(tag=tag, did=d["id"], turn=t, pre_tokens=len(pre_ids),
                       ttft_ms=tts, ttft_mean_ms=sum(tts) / len(tts))
        except torch.OutOfMemoryError:   # R2 c0_cache 同款防护：单档 OOM 记录后继续
            out = dict(tag=tag, did=d["id"], turn=t, oom=True)
            print(f"[{tag}] C0-cache OOM alloc={torch.cuda.memory_allocated(dev)/2**30:.2f}GiB", flush=True)
        past = None   # R21-3 教训：末轮 past 存活会以 O(N) 污染后续段
        gc.collect(); torch.cuda.empty_cache()
        return out

    # --- 固定读数：拼接长对话深度扫档（判据 4「不随深度增长」）+ C0-cache 参照 ---
    # no_grad 对齐 R2 p3_latency 口径（78ms 参照出处）；无 no_grad 时 autograd 图随 past 的
    # cat 结果跨调用累积（c0_cache 连环 OOM 根因，冒烟实测 539tk prefill +3.91GiB）。
    # 与 p3_r3（R3，无 no_grad）的实现差异在 REPORT_R4 注明。
    rows = []
    with torch.no_grad():
        for dep in tuple(int(x) for x in a.depths.split(",")):
            rows.append(full_row(big, dep, f"d{dep}"))
            gc.collect(); torch.cuda.empty_cache()
            print(f"[mem] after d{dep} full_row alloc={torch.cuda.memory_allocated(dev)/2**30:.2f}GiB", flush=True)
            rows.append(c0_cache_row(big, dep, f"c0cache_d{dep}"))
            print(f"[mem] after c0cache_d{dep} alloc={torch.cuda.memory_allocated(dev)/2**30:.2f}GiB", flush=True)
    res = dict(ckpt=a.ckpt, M=M, CH=CH, block_budget_ms=BUDGET_MS, K=a.K, k=a.k,
               gpu=torch.cuda.get_device_name(dev), write_side=w_side, rows=rows)
    res["block_budget_ok"] = bool(all(
        max(r["conds"][c].get("block_ms", [0])) <= BUDGET_MS for r in rows
        for c in r.get("conds", {})))
    res["index_bytes_by_depth"] = dict(
        d30=len(big["turns"][:30]), d200=200,
        per_turn=dict(rtxt=w_side["rtxt_index_bytes_per_turn"],
                      rrep=w_side["rrep_index_bytes_per_turn"]))
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("DONE ->", a.out, flush=True)


if __name__ == "__main__":
    main()
