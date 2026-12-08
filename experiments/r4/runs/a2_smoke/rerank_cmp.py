"""A2 预研 2：真实场景重排对比（val_r4_short，仅选型预研不进判据）。

同一 bge-m3 召回 top-10，分别用 v2-m3 与 gemma（m3 口径：单串 Query/Document + 末位
yes−no logit，左 padding 批处理）重排，比较：
  - recall@k（gold turn 进重排后 top-k），k ∈ {2,5}；纯 embedding 序作底
  - gold 平均秩（重排后 gold 的名次，越小越好）
  - 每 query 重排耗时（P4 预算相关）
probe 只取 gold_turn ≥ 0 者（mid/update；profile 的 gold 在 system）。
"""
import json, sys, time
import torch

sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
sys.path.insert(0, "/cache/zhangjing/samantha/r4/code")
from v1_eval import Retriever, build_index, gold_turn_of  # noqa: E402
from h2_eval import probe_points  # noqa: E402
from transformers import AutoTokenizer, AutoModelForCausalLM  # noqa: E402

GEMMA = "/cache/zhangjing/models/bge-reranker-v2-gemma"
DATA = "/cache/zhangjing/samantha/r4/data/val_r4_short.jsonl"
K = 10

ds = {}
for line in open(DATA):
    d = json.loads(line)
    ds[d["id"]] = d
probes = []
for did in sorted(ds):
    probes += probe_points(ds[did])
probes = [p for p in probes if gold_turn_of(ds[p["did"]], p["probe"]) >= 0]
print(f"dialogs {len(ds)} probes(with gold) {len(probes)}", flush=True)

rt = Retriever(0)
gtok = AutoTokenizer.from_pretrained(GEMMA)
gtok.padding_side = "left"  # 末位取真实最后 token
gmodel = AutoModelForCausalLM.from_pretrained(GEMMA, dtype=torch.float16,
                                              device_map={"": 0}).eval()
yes_ids = [gtok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes", " Yes")]
no_ids = [gtok.encode(t, add_special_tokens=False)[0] for t in ("No", "no", " No")]


@torch.no_grad()
def gemma_scores(query, cands, bs=16):
    out = []
    for i in range(0, len(cands), bs):
        s = [f"Query: {query} Document: {c} Relevant:" for c in cands[i:i + bs]]
        e = gtok(s, padding=True, truncation=True, max_length=512,
                 return_tensors="pt").to(gmodel.device)
        lg = gmodel(**e).logits[:, -1].float()  # 左 padding → -1 是真实末位
        out.append(lg[:, yes_ids].mean(1) - lg[:, no_ids].mean(1))
    return torch.cat(out).cpu()


def recall_and_rank(order_hits, gold, k_list=(2, 5)):
    """order_hits：按分排序后的 turn 列表。"""
    rec = {k: 0 for k in k_list}
    rank = len(order_hits) + 1
    for j, t in enumerate(order_hits):
        if t == gold:
            rank = j + 1
            break
    for k in k_list:
        if gold in order_hits[:k]:
            rec[k] = 1
    return rec, rank


stats = {m: dict(n=0, rec={2: 0, 5: 0}, rank_sum=0, t_rerank=0.0)
         for m in ("embed", "v2m3", "gemma")}
for i, p in enumerate(probes):
    d, t, pr = ds[p["did"]], p["turn"], p["probe"]
    gt = gold_turn_of(d, pr)
    texts, turns, embs = build_index(rt, gtok, d, up_to=t - 1)
    if gt >= t or gt not in turns:
        continue  # gold 不在可检范围（理论不该发生，防御）
    q = p["q"]
    sims = (embs @ rt.embed([q])[0]).float().cpu()
    topK = sorted(range(len(turns)), key=lambda j: -float(sims[j]))[:K]
    cand_turns = [turns[j] for j in topK]
    cand_texts = [texts[j] for j in topK]
    gold = gt
    # 纯 embedding 序
    rec, rk = recall_and_rank(cand_turns, gold)
    s = stats["embed"]; s["n"] += 1; s["rec"][2] += rec[2]; s["rec"][5] += rec[5]; s["rank_sum"] += rk
    # v2-m3 重排
    t0 = time.time()
    sc = rt.rerank_scores(q, cand_texts)
    stats["v2m3"]["t_rerank"] += time.time() - t0
    order = [cand_turns[j] for j in sc.argsort(descending=True).tolist()]
    rec, rk = recall_and_rank(order, gold)
    s = stats["v2m3"]; s["n"] += 1; s["rec"][2] += rec[2]; s["rec"][5] += rec[5]; s["rank_sum"] += rk
    # gemma 重排
    t0 = time.time()
    gsc = gemma_scores(q, cand_texts)
    stats["gemma"]["t_rerank"] += time.time() - t0
    order = [cand_turns[j] for j in gsc.argsort(descending=True).tolist()]
    rec, rk = recall_and_rank(order, gold)
    s = stats["gemma"]; s["n"] += 1; s["rec"][2] += rec[2]; s["rec"][5] += rec[5]; s["rank_sum"] += rk
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(probes)} done", flush=True)

print(f"\n== 结果（n={stats['embed']['n']}，同一 top-{K} 候选池，配对）==", flush=True)
for m, s in stats.items():
    n = s["n"]
    print(f"{m:6s} recall@2 {s['rec'][2]/n:.3f}  recall@5 {s['rec'][5]/n:.3f}  "
          f"gold平均秩 {s['rank_sum']/n:.2f}  重排耗时/query {s['t_rerank']/max(n,1)*1000:.0f}ms", flush=True)
json.dump({m: {kk: ({k2: v2 / s["n"] for k2, v2 in vv.items()} if kk == "rec" else vv)
               for kk, vv in s.items()} for m, s in stats.items()},
          open("/cache/zhangjing/samantha/r4/results/a2_rerank_smoke.json", "w"),
          ensure_ascii=False, indent=1)
