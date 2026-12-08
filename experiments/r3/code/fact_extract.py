"""R-fact 结构化写入：本地 Instruct（Qwen3-8B no-thinking）逐轮抽取 (key, value, turn) 事实。

离线跑一次并缓存（r3/runs/v1/facts_<tag>.json）；评测（v1_eval 的 Rfact 条件）加载缓存：
- 同 key 新值覆盖旧值（写入侧覆盖，GOAL_R3 §1.2/§2）；
- 事实条目带陈述轮 turn 与原文，检索时只取 turn < t-1（排除短窗）。

用法:
  fact_extract.py --gpu 0 --data r2/data/v3_val.jsonl --out r3/runs/v1/facts_val.json
"""
import argparse, json, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = "/cache/zhangjing/samantha"
MP = "/cache/zhangjing/models/Qwen3-8B"

PROMPT = """你从电话对话的一轮里抽取用户亲口说的、关于自己的持久事实。要求：
1. 只抽用户自己亲口说的信息：不要抽助手说的话、助手给的建议或推荐，不要从常识猜；
2. 这轮只是闲聊、没有新事实时输出空数组，宁可漏不可滥；
3. key 从这个词表里选最贴切的一个：职业、住址、宠物、忌口、家人、健康、爱好、出行计划、学习计划、物品、其他；
4. value 用用户原话中的关键内容，一个完整短语（如"在医院当护士"），不要只写代词；
5. 只输出 JSON 数组本身，不要别的文字。

例子1：
用户：对了，跟你说我上周换工作了，现在在医院当护士。
Samantha：恭喜呀！新工作还习惯吗？
输出：[{{"key": "职业", "value": "在医院当护士"}}]

例子2：
用户：今天可把我累坏了。
Samantha：辛苦啦，吃饭了没？
输出：[]

例子3：
用户：我妈下个月要来我这儿住，对了我是素食者，点外卖注意别给我推荐肉的了。
Samantha：记下啦，那以后推荐都按素食来。
输出：[{{"key": "家人", "value": "妈妈下个月要来住"}}, {{"key": "忌口", "value": "素食者"}}]

本轮对话：
用户：{user}
Samantha：{assistant}
输出："""


def extract_round(model, tok, u, a_):
    txt = PROMPT.format(user=u, assistant=a_)
    msgs = [{"role": "user", "content": txt}]
    ids = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                      enable_thinking=False), add_special_tokens=False,
              return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    t = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
    if "<think" in t:
        t = t.split("</think")[-1].lstrip(">").strip()
    t = t.split("\n")[0].strip()
    try:
        i, j = t.find("["), t.rfind("]")
        items = json.loads(t[i:j + 1]) if i >= 0 and j > i else []
        out = []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and it.get("key") and it.get("value") and \
               isinstance(it["key"], str) and isinstance(it["value"], str):
                out.append(dict(key=it["key"][:20], value=it["value"][:80]))
        return out
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ds = {}
    for line in open(a.data):
        d = json.loads(line)
        ds[d["id"]] = d
    if a.limit:
        ds = {k: ds[k] for k in sorted(ds)[:a.limit]}
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                 device_map={"": a.gpu}).eval()
    res = {}
    if os.path.exists(a.out):
        res = json.load(open(a.out))
        print(f"resume: {len(res)} dialogs", flush=True)
    t0 = time.time()
    for n, did in enumerate(sorted(ds)):
        if str(did) in res:
            continue
        d = ds[did]
        rows = []
        for t in range(len(d["turns"])):
            items = extract_round(model, tok, d["turns"][t]["user"], d["turns"][t]["assistant"])
            for it in items:
                rows.append(dict(key=it["key"], value=it["value"], turn=t))
        res[str(did)] = rows
        if n % 10 == 0:
            json.dump(res, open(a.out, "w"), ensure_ascii=False)
            nturns = sum(len(d["turns"]) for d in list(ds.values())[:n + 1])
            print(f"{n+1}/{len(ds)} dialogs, turns~{nturns} ({(time.time()-t0)/60:.1f}min)", flush=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False)
    print("ALL DONE", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
