"""A2 预研：bge-reranker-v2-gemma（Gemma-2b CausalLM）打分口径实测。

官方 FlagEmbedding 对 gemma 版 reranker 的取法记不准（logits[:, 0] 的语义存疑），
用已知相关/无关对 + 与 v2-m3 分数的相关性实证选出正确提取方式。仅冒烟，不进判据。

候选口径：
  m1  pair 编码（tokenizer[[q, d]]）后 logits[:, 0]（FlagEmbedding 记忆中的用法）
  m2  pair 编码后最后非 pad 位置的 "Yes" token logit − "No" token logit
  m3  单串 "Query: q Document: d" 同上（末位置 yes/no）
判据：3 组相关对 vs 无关对的区分度（AUC）+ 与 v2-m3 打分的 Spearman 相关。
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification

GEMMA = "/cache/zhangjing/models/bge-reranker-v2-gemma"
V2M3 = "/cache/zhangjing/models/bge-reranker-v2-m3"

q_rel = [  # (query, 相关候选, 无关候选)
    ("你平时喜欢吃什么？", "我晚饭吃了番茄鸡蛋面，特别香。", "明天有雨，记得带伞。"),
    ("上次旅行去了哪里？", "我们五一去了青岛，海边风很大。", "我家猫今天打翻了花瓶。"),
    ("你养了什么宠物？", "我养了一只兔子叫奶糖。", "我在学 Python 编程。"),
]
queries = [q for q, _, _ in q_rel]
cands = []           # 6 候选：每组的 rel, irr 交替
labels = []          # 1=rel 0=irr
for _, rel, irr in q_rel:
    cands += [rel, irr]
    labels += [1, 0]
qs = [q for q, _, _ in q_rel for _ in (0, 1)]

tok = AutoTokenizer.from_pretrained(GEMMA)
model = AutoModelForCausalLM.from_pretrained(GEMMA, dtype=torch.float16,
                                             device_map={"": 0}).eval()

yes_ids = [tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes", " Yes")]
no_ids = [tok.encode(t, add_special_tokens=False)[0] for t in ("No", "no", " No")]
print("yes_ids", yes_ids, "no_ids", no_ids, flush=True)


@torch.no_grad()
def m1_pair_logits0():
    e = tok(list(zip(qs, cands)), padding=True, truncation=True, max_length=512,
            return_tensors="pt").to(model.device)
    out = model(**e).logits  # [B, L, V]
    return out[:, 0].float().cpu()  # [B, V]


@torch.no_grad()
def m2_pair_last_yes():
    e = tok(list(zip(qs, cands)), padding=True, truncation=True, max_length=512,
            return_tensors="pt").to(model.device)
    out = model(**e).logits
    L = e["input_ids"].shape[1]
    lens = e["attention_mask"].sum(1) - 1
    s = []
    for b, l in enumerate(lens.tolist()):
        s.append(out[b, l, yes_ids].float().mean().item() - out[b, l, no_ids].float().mean().item())
    return torch.tensor(s)


@torch.no_grad()
def m3_str_last_yes():
    s = []
    for q, d in zip(qs, cands):
        t = f"Query: {q} Document: {d} Relevant:"
        e = tok(t, return_tensors="pt").to(model.device)
        out = model(**e).logits[0, -1]
        s.append(out[yes_ids].float().mean().item() - out[no_ids].float().mean().item())
    return torch.tensor(s)


def auc(scores, labels):
    """区分度：AUC（rel > irr 的比例，同 query 内比较）。"""
    s = scores.tolist()
    good = [s[i] for i in range(0, 6, 2)]
    bad = [s[i] for i in range(1, 6, 2)]
    wins = sum(g > b for g, b in zip(good, bad))
    return wins / 3.0


print("== m1: pair logits[:,0] 前 5 维 + 各行 argmax ==", flush=True)
m1 = m1_pair_logits0()
print("shape", m1.shape, "argmax", m1.argmax(1).tolist(), "maxv",
      m1.max(1).values.round(decimals=2).tolist(), flush=True)
# m1 若为 [B,V]，取 argmax token 无意义则提示
print("== m2: pair last-pos yes-no ==", m2_pair_last_yes().round(decimals=3).tolist(),
      "AUC", auc(m2_pair_last_yes(), labels), flush=True)
print("== m3: single-str last-pos yes-no ==", m3_str_last_yes().round(decimals=3).tolist(),
      "AUC", auc(m3_str_last_yes(), labels), flush=True)

# 与 v2-m3 分数的对照
del model
torch.cuda.empty_cache()
rt = AutoModelForSequenceClassification.from_pretrained(
    V2M3, dtype=torch.float16, device_map={"": 0}).eval()
rtk = AutoTokenizer.from_pretrained(V2M3)
with torch.no_grad():
    e = rtk([[q, d] for q, d in zip(qs, cands)], padding=True, truncation=True,
            max_length=512, return_tensors="pt").to(rt.device)
    v2m3 = rt(**e).logits.view(-1).float().cpu()
print("== v2-m3 scores ==", v2m3.round(decimals=3).tolist(), "AUC", auc(v2m3, labels), flush=True)
