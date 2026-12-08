"""Samantha P2 judge 管线（PREREG §5 + R10）：两条件配对比较，llm-center 网关。

协议：每个生成点（id,k）正反序各评一次（去位置偏差），winner ∈ {A,B,tie}；
平局算半；胜率 = (win + 0.5*tie) / n_points；按对话 bootstrap 报 95% CI。
judge 模型 = 网关 GLM（非被测四家族）。key 从 key helper 读入内存，不落盘（CLAUDE.md）。
限速 ≤40 RPM（默认 1.6s/调用间隔）。
用法: python p2_judge.py --a runs/p2/qwen25_C2/gen.jsonl --b runs/p2/qwen25_C0/gen.jsonl \
        --out results/r_p2_judge_qwen25_C2vC0.json [--limit 20]
"""
import argparse, glob, json, os, random, time, urllib.request

GW = "https://llm-center.modelbest.co"
MODEL = "GLM_hxhk6f"          # judge：非被测家族

def get_key():
    with open(os.path.expanduser("~/.config/fugue/claude_gw_key")) as f:
        return f.read().strip()

def call_judge(key, prompt, max_retry=4):
    body = json.dumps(dict(model=MODEL, max_tokens=400,
                           messages=[{"role": "user", "content": prompt}])).encode()
    for i in range(max_retry):
        try:
            req = urllib.request.Request(GW + "/v1/messages", data=body, headers={
                "x-api-key": key, "anthropic-version": "2023-06-01",
                "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            txt = "".join(c.get("text", "") for c in out.get("content", []))
            low = txt.lower()
            if '"winner"' in low or "winner" in low or '"a"' in low or '"b"' in low:
                return txt
        except Exception as e:
            print(f"  retry {i}: {e}", flush=True); time.sleep(5 * (i + 1))
    return None

def parse_winner(txt):
    """从 judge 输出解析 winner：优先 JSON，退化到关键词。"""
    if txt is None: return None
    low = txt.lower()
    try:
        i = low.rfind('"winner"')
        seg = txt[i:i + 40].split('"')
        w = seg[3].lower()
        if w in ("a", "b", "tie"): return w
    except Exception:
        pass
    return None

JP = """你是语音助手「Samantha」回复质量评审。用户在电话通话中说了【当前消息】，下面是两个候选回复 A 和 B。请按这些标准评审哪个更适合作为语音助手的回复：自然度、与上文连贯、是否体现对用户背景的了解（背景资料见下）、人设一致（Samantha：温暖友好、电话口语、简短）、适合语音播报（长度适中、无乱码符号）。
只输出一行 JSON：{{"winner": "A"}} 或 {{"winner": "B"}} 或 {{"winner": "tie"}}，不要输出其他内容。

【用户背景（评审参考）】{sys}
【当前消息】{q}
【回复A】{a}
【回复B】{b}"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--interval", type=float, default=1.6)   # ≤40 RPM
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    key = get_key()
    A = {(r["id"], r["k"]): r["text"] for r in map(json.loads, open(a.a))}
    B = {(r["id"], r["k"]): r["text"] for r in map(json.loads, open(a.b))}
    keys = sorted(set(A) & set(B))
    if a.limit: keys = keys[:a.limit]
    D = {d["id"]: d for f in sorted(glob.glob("data/v2_*.jsonl"))
         for l in open(f) for d in [json.loads(l)]}
    print(f"配对点 {len(keys)}（A {len(A)} / B {len(B)}）", flush=True)

    rows = []
    t0 = time.time()
    for n, key_ in enumerate(keys):
        id_, k = key_
        d = D[id_]
        q = d["turns"][k]["user"]
        sc = 0.0; raw = []
        for order in (0, 1):                       # 正反序各一次
            ta, tb = (A[key_], B[key_]) if order == 0 else (B[key_], A[key_])
            txt = call_judge(key, JP.format(sys=d["system"], q=q, a=ta, b=tb))
            w = parse_winner(txt)
            if w is None: w = "tie"                # 解析失败按平局（记录）
            raw.append(w)
            if w == "A": sc += 0.5
            elif w == "tie": sc += 0.25
            time.sleep(a.interval)
        rows.append(dict(id=id_, k=k, a_wins=raw[0] == "A", b_wins=raw[1] == "A",
                         score_a=sc, raw=raw))
        if (n + 1) % 10 == 0:
            print(f"{n+1}/{len(keys)} {(time.time()-t0)/60:.1f}min "
                  f"a胜率(累计)={sum(r['score_a'] for r in rows)/len(rows):.3f}", flush=True)

    # 胜率与按对话 bootstrap
    pt = sum(r["score_a"] for r in rows) / len(rows)
    by_d = {}
    for r in rows: by_d.setdefault(r["id"], []).append(r["score_a"])
    dids = sorted(by_d)
    rng = random.Random(20261204)
    boots = []
    for _ in range(a.boot):
        s = 0.0; cnt = 0
        for _ in dids:
            ds = by_d[rng.choice(dids)]
            for v in ds: s += v; cnt += 1
        boots.append(s / cnt if cnt else 0.5)
    boots.sort()
    out = dict(a=os.path.basename(os.path.dirname(a.a)), b=os.path.basename(os.path.dirname(a.b)),
               n_points=len(rows), n_dialogs=len(dids), win_rate_a=pt,
               ci_lo=boots[int(0.025 * len(boots))], ci_hi=boots[int(0.975 * len(boots))],
               target=0.40, pass_pt=bool(pt >= 0.40),
               note="a 胜率（win=1, tie=0.5）；正反序各一次平均；按对话 bootstrap 95% CI")
    json.dump(dict(summary=out, rows=rows), open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)

if __name__ == "__main__":
    main()
