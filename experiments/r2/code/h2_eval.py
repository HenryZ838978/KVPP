"""H2 生成式主判据（PREREG_R2 §5/§6，test_v3 只读一次）。

--mode gen：test_v3 全部探针轮 + 正常轮抽样（循环率），逐条件贪心生成 + §6 规则评分，
  每条件落盘 r2/results/r_h2_gen_<cond>.json（逐点明细，含回复原文与问句）。
  条件：C0 完整前缀 / C3f 短窗无 profile / C3p 短窗+profile / C9 sink4+滑窗(M+128) / C7 mem+短窗。
  （C8 辅臂另脚本产 mem 后并入本表。）
--mode judge：两条件配对（网关 judge，R1 code/p2_judge.py 协议：正反各一、每序 A=0.5/tie=0.25/B=0
  累加成 [0,1] 分、按对话分层采样 ≤400 点 seed 20261205、按对话 bootstrap 95% CI、≤40 RPM、key 不落盘）。
用法:
  h2_eval.py --mode gen --gpu 0 --ckpt r2/runs/h1/best.pt --conds C0,C3f,C3p,C9,C7
  h2_eval.py --mode judge --pairs C7:C0,C3p:C0,C3f:C0,C9:C0
"""
import argparse, collections, json, random, time, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h1_train import (LoRALinear, install_lora, make_cache, write_seg, render, win_msgs,
                       turn_seg_text, load_dialogs)

ROOT = "/cache/zhangjing/samantha"
MP = "/cache/zhangjing/models/Qwen3-8B"


@torch.no_grad()
def greedy(model, tok, prompt_ids, past=None, max_new=96):
    """R1 口径贪心：EOS 或文本级双换行/\\n用户 停。主配置（无 adapter）。"""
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
    if len(t) < 12:
        return 1.0
    tail = t[len(t) // 2:]
    for n in (2, 3, 4, 5, 6):
        grams = [tail[i:i + n] for i in range(len(tail) - n)]
        if grams and len(set(grams)) / len(grams) < 0.5:
            return len(set(grams)) / len(grams)
    return 1.0


def score(reply, pr, bank):
    """PREREG_R2 §6 规则评分：1 对 / 0 错（与 h0_write 同口径）。"""
    if pr["style"] == "implicit":
        ok = (not any(x in reply for x in pr["avoid"])) and any(x in reply for x in bank["food_words"])
        return int(ok)
    hit = any(x in reply for x in pr["expect"])
    if not hit:
        return 0
    pool = bank["pools"].get(pr.get("pool_key", ""), [])
    bad = [x for x in pool if x not in pr["expect"] and x in reply]
    return 0 if bad else 1


def probe_points(d):
    return [dict(did=d["id"], turn=pr["turn"], q=pr["question"], probe=pr)
            for pr in d["probes"] if pr["turn"] >= 1]


def normal_points(d):
    pt = {p["turn"] for p in d["probes"]}
    st = {f["turn"] for f in d["facts"] if f["cls"] in ("mid", "update")}
    return [(d["id"], t) for t in range(5, len(d["turns"])) if t not in pt and t not in st]


def depth_bucket(t):
    for hi, name in ((5, "d5"), (20, "d20"), (50, "d50")):
        if t <= hi:
            return name
    return "d50+"


def prefix_msgs(d, t, q):
    m = [{"role": "system", "content": d["system"]}]
    for tr in d["turns"][:t]:
        m += [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]
    m.append({"role": "user", "content": q})
    return m


def gen_plain(model, tok, d, t, q, cond, WIN):
    """非 C7 条件的单点生成。q=问句（探针题库原文或正常轮 user 原文）。"""
    if cond in ("C3f", "C3p"):
        msgs = ([{"role": "system", "content": d["system"]}] if cond == "C3p" else []) + win_msgs(d, t)
    else:
        msgs = prefix_msgs(d, t, q)
    full = tok(render(tok, msgs), add_special_tokens=False).input_ids
    if cond == "C9":
        full = full if len(full) <= WIN else full[:4] + full[-(WIN - 4):]
    return greedy(model, tok, torch.tensor([full], device=model.device))


@torch.no_grad()
def c7_sweep(model, tok, ds, wemb, bank, probes, normals, M, mp=0):
    """C7：逐对话一遍扫描——写 profile → 逐轮（先按 t 生成再写本轮），与训练顺序一致。
    probes/normals: {(did, t): 点}。mp>0 时前 mp 槽冻结（B 变体），每轮只重写后 M-mp 槽。"""
    pmap = {(p["did"], p["turn"]): p for p in probes}
    nmap = {(did, t): q for did, t, q in normals}
    rows, loops, ngens = [], 0, []
    t0 = time.time()
    for did in sorted(ds):
        d = ds[did]
        sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
        mem_k, mem_v = write_seg(model, sys_ids, wemb)
        for t in range(len(d["turns"])):
            if (did, t) in pmap:
                p = pmap[(did, t)]
                pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                  device=model.device)
                g = greedy(model, tok, pi, past=make_cache(model, mem_k, mem_v))
                rows.append(dict(did=did, turn=t, q=p["q"], cls=p["probe"]["cls"], style=p["probe"]["style"],
                                 depth=depth_bucket(t), reply=g, sc=score(g, p["probe"], bank)))
            if (did, t) in nmap:
                pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                                  device=model.device)
                g = greedy(model, tok, pi, past=make_cache(model, mem_k, mem_v))
                loops += int(rep_score(g) < 1.0)
                ngens.append(g)
            if t < len(d["turns"]) - 1:  # 末轮不必写
                seg = torch.tensor([tok(turn_seg_text(tok, d, t), add_special_tokens=False).input_ids],
                                   device=model.device)
                mem_k, mem_v = write_seg(model, seg, wemb[:, mp:] if mp else wemb,
                                          mem_k, mem_v, mp=mp)
        if len(rows) % 100 < 5:
            print(f"C7 {len(rows)}/{len(pmap)} acc {sum(r['sc'] for r in rows)/max(1,len(rows)):.3f} "
                  f"loops {loops}/{len(ngens)} {(time.time()-t0)/60:.1f}min", flush=True)
    return rows, loops, ngens


@torch.no_grad()
def c8_sweep(model, tok, ds, P, S, bank, probes, normals):
    """C8：读出轮 t 的 mem = write(seg_{t-1}, P(S_{t-1}))，past=None（历史只在冻结 S 里）。"""
    pmap = {(p["did"], p["turn"]): p for p in probes}
    nmap = {(did, t): q for did, t, q in normals}
    rows, loops, ngens = [], 0, []
    t0 = time.time()
    for did in sorted(ds):
        d = ds[did]
        for t in range(1, len(d["turns"])):
            if (did, t) not in pmap and (did, t) not in nmap:
                continue
            if (did, t - 1) not in S:
                continue
            pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                              device=model.device)
            if t == 1:
                seg = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
            else:
                seg = torch.tensor([tok(turn_seg_text(tok, d, t - 1), add_special_tokens=False).input_ids],
                                   device=model.device)
            wemb = P(S[(did, t - 1)].to(model.device).float()).to(torch.bfloat16)
            mem_k, mem_v = write_seg(model, seg, wemb)
            g = greedy(model, tok, pi, past=make_cache(model, mem_k, mem_v))
            if (did, t) in pmap:
                p = pmap[(did, t)]
                rows.append(dict(did=did, turn=t, q=p["q"], cls=p["probe"]["cls"], style=p["probe"]["style"],
                                 depth=depth_bucket(t), reply=g, sc=score(g, p["probe"], bank)))
            else:
                loops += int(rep_score(g) < 1.0)
                ngens.append(g)
        if len(rows) % 100 < 5:
            print(f"C8 {len(rows)}/{len(pmap)} acc {sum(r['sc'] for r in rows)/max(1,len(rows)):.3f} "
                  f"loops {loops}/{len(ngens)} {(time.time()-t0)/60:.1f}min", flush=True)
    return rows, loops, ngens


@torch.no_grad()
def h0_sweep(model, tok, ds, wemb, bank, probes, normals, mismatch=False):
    """H0 条件（R18-2 对照）：真 H0 ckpt，profile 单段写入 mem（与 r_h0.json 的 eval 同配置），
    所有读点共用同一 mem——用于验证 h2_eval 生成链路能重现 H0 的已知读数。
    mismatch=True（R24-2 生成侧 B0 护栏）：改用**上一条对话**的 mem_0——若 profile 类 acc 不崩，
    则 B0 的槽没有携带 profile，工程结论不成立。"""
    pmap = {(p["did"], p["turn"]): p for p in probes}
    nmap = {(did, t): q for did, t, q in normals}
    rows, loops, ngens = [], 0, []
    pm = [None]   # 上一条对话的 (mk, mv)
    t0 = time.time()
    for did in sorted(ds):
        d = ds[did]
        sys_ids = torch.tensor([tok(d["system"], add_special_tokens=True).input_ids], device=model.device)
        own_k, own_v = write_seg(model, sys_ids, wemb)
        if mismatch and pm[0] is not None:
            mem_k, mem_v = pm[0]
        else:
            mem_k, mem_v = own_k, own_v
        for t in range(1, len(d["turns"])):
            if (did, t) not in pmap and (did, t) not in nmap:
                continue
            pi = torch.tensor([tok(render(tok, win_msgs(d, t)), add_special_tokens=False).input_ids],
                              device=model.device)
            g = greedy(model, tok, pi, past=make_cache(model, mem_k, mem_v))
            if (did, t) in pmap:
                p = pmap[(did, t)]
                rows.append(dict(did=did, turn=t, q=p["q"], cls=p["probe"]["cls"], style=p["probe"]["style"],
                                 depth=depth_bucket(t), reply=g, sc=score(g, p["probe"], bank)))
            else:
                loops += int(rep_score(g) < 1.0)
                ngens.append(g)
        if len(rows) % 50 < 3:
            print(f"H0 {'mm ' if mismatch else ''}{len(rows)}/{len(pmap)} acc {sum(r['sc'] for r in rows)/max(1,len(rows)):.3f} "
                  f"loops {loops}/{len(ngens)} {(time.time()-t0)/60:.1f}min", flush=True)
        pm[0] = (own_k, own_v)
    return rows, loops, ngens


def gen_mode(a, model, tok, ds, bank):
    ck = None
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu")
        install_lora(model, ck["lora_r"])
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.data.copy_(ck["lora"][n].to(p.dtype))
        print(f"ckpt loaded M={ck['M']} lora_r={ck['lora_r']}", flush=True)
    M = ck["M"] if ck else 64
    mp = ck.get("mp", 0) if ck else 0
    WIN = M + 128
    probes, normals = [], []
    for did in sorted(ds):
        probes += [p for p in probe_points(ds[did]) if not a.cls or p["probe"]["cls"] == a.cls]
        for did_, t in normal_points(ds[did]):
            normals.append((did_, t, ds[did_]["turns"][t]["user"]))
    random.Random(20261205).shuffle(normals)
    normals = normals[:120]
    print(f"probes {len(probes)}, normal {len(normals)}, conds {a.conds}", flush=True)

    for cond in a.conds.split(","):
        t0 = time.time()
        if cond in ("H0", "H0mm"):
            assert ck is not None, "H0/H0mm 需要 --ckpt（真 H0 ckpt）"
            wemb = torch.nn.Parameter(ck["wtok"]).to(model.device).to(torch.bfloat16).unsqueeze(0)
            rows, loops, ngens = h0_sweep(model, tok, ds, wemb, bank, probes, normals,
                                         mismatch=(cond == "H0mm"))
        elif cond == "C8":
            from c8_train import SlotProj
            ck8 = torch.load(a.c8_ckpt, map_location="cpu", weights_only=False)
            P = SlotProj(ck8["M"]).to(model.device).float()
            P.load_state_dict(ck8["P"])
            P.eval()
            S = torch.load(a.c8_states, map_location="cpu", weights_only=False)["S"]
            rows, loops, ngens = c8_sweep(model, tok, ds, P, S, bank, probes, normals)
        elif cond == "C7":
            assert ck is not None, "C7 需要 --ckpt"
            wemb = torch.nn.Parameter(ck["wtok"]).to(model.device).to(torch.bfloat16).unsqueeze(0)
            rows, loops, ngens = c7_sweep(model, tok, ds, wemb, bank, probes, normals, M, mp)
        else:
            rows, loops, ngens = [], 0, []
            for i, p in enumerate(probes):
                g = gen_plain(model, tok, ds[p["did"]], p["turn"], p["q"], cond, WIN)
                rows.append(dict(did=p["did"], turn=p["turn"], q=p["q"], cls=p["probe"]["cls"],
                                 style=p["probe"]["style"], depth=depth_bucket(p["turn"]), reply=g,
                                 sc=score(g, p["probe"], bank)))
                if i % 100 == 0:
                    print(f"{cond} {i}/{len(probes)} acc {sum(r['sc'] for r in rows)/(i+1):.3f} "
                          f"{(time.time()-t0)/60:.1f}min", flush=True)
            for did, t, q in normals:
                g = gen_plain(model, tok, ds[did], t, q, cond, WIN)
                loops += int(rep_score(g) < 1.0)
                ngens.append(g)
        think = sum("<think" in g for g in ngens)
        out = dict(cond=cond, created=time.strftime("%F %T"), n_probes=len(rows), n_normal=len(normals),
                   acc=sum(r["sc"] for r in rows) / max(1, len(rows)),
                   loop_rate=loops / max(1, len(normals)), think_hits=think, mp=(mp if cond in ("C7",) else 0),
                   per_point=rows)
        path = f"{ROOT}/r2/results/r_h2_gen_{cond}{a.tag}.json"
        json.dump(out, open(path, "w"), ensure_ascii=False)
        print(f"written {path} acc={out['acc']:.4f} loop={out['loop_rate']:.4f} "
              f"({(time.time()-t0)/60:.1f}min)", flush=True)


# ---------------- judge（R1 p2_judge.py 协议） ----------------
GW = "https://llm-center.modelbest.co"
JMODEL = "GLM_hxhk6f"
JP = """你是语音助手「Samantha」回复质量评审。用户在电话通话中说了【当前消息】，下面是两个候选回复 A 和 B。请按这些标准评审哪个更适合作为语音助手的回复：回复是否自然、与最近对话连贯衔接、像电话口语、长度适合语音播报（简洁、无乱码符号）、人设一致（Samantha：温暖友好、电话口语、简短）。
注意：不要评价回复是否记得用户背景资料里的具体事实——那由另一套规则评分器单独评测，你只评回复的生成质量（自然度/连贯/口语/播报适合度）。
只输出一行 JSON：{{"winner": "A"}} 或 {{"winner": "B"}} 或 {{"winner": "tie"}}，不要输出其他内容。

【最近对话】{hist}
【当前消息】{q}
【回复A】{a}
【回复B】{b}"""


def get_key():
    with open(os.path.expanduser("~/.config/fugue/claude_gw_key")) as f:
        return f.read().strip()


def call_judge(key, prompt):
    import urllib.request
    body = json.dumps(dict(model=JMODEL, max_tokens=400,
                           messages=[{"role": "user", "content": prompt}])).encode()
    for i in range(4):
        try:
            req = urllib.request.Request(GW + "/v1/messages", data=body, headers={
                "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            txt = "".join(c.get("text", "") for c in out.get("content", []))
            if "winner" in txt.lower():
                return txt
        except Exception as e:
            print(f"  retry {i}: {e}", flush=True)
            time.sleep(5 * (i + 1))
    return None


def parse_winner(txt):
    if txt is None:
        return None
    try:
        i = txt.lower().rfind('"winner"')
        w = txt[i:i + 40].split('"')[3].lower()
        if w in ("a", "b", "tie"):
            return w
    except Exception:
        pass
    return None


def judge_mode(a, ds):
    key = get_key()
    results = {}
    for pair in a.pairs.split(","):
        ca, cb = pair.split(":")
        ga = json.load(open(f"{ROOT}/r2/results/r_h2_gen_{ca}{a.tag}.json"))
        gb = json.load(open(f"{ROOT}/r2/results/r_h2_gen_{cb}{a.tag}.json"))
        bmap = {(r["did"], r["turn"]): r for r in gb["per_point"]}
        pts = [(r, bmap[(r["did"], r["turn"])]) for r in ga["per_point"]
               if (r["did"], r["turn"]) in bmap]
        # 按对话分层采样 ≤400（seed 20261205）：轮转取每对话首点，保证对话覆盖
        rng = random.Random(20261205)
        by_d = collections.defaultdict(list)
        for pr in pts:
            by_d[pr[0]["did"]].append(pr)
        dialogs = sorted(by_d)
        rng.shuffle(dialogs)
        picked = []
        while len(picked) < a.max_points and any(by_d.values()):
            for did in dialogs:
                if by_d[did] and len(picked) < a.max_points:
                    picked.append(by_d[did].pop(0))
        # 正反各一：每序 A=0.5 / tie=0.25 / B=0，累加成 [0,1] 点分（R1 口径）
        detail = []
        t0 = time.time()
        for i, (ra, rb) in enumerate(picked):
            d = ds[ra["did"]]
            q = ra.get("q") or d["turns"][ra["turn"]]["user"]
            # R28：judge 只见最近 2–3 轮对话（判连贯），不见 profile 原文（原版把答案喂给评委 → rubric 失效）
            t = ra["turn"]
            hist = "\n".join(f"用户：{d['turns'][i]['user']}\nSamantha：{d['turns'][i]['assistant']}"
                             for i in range(max(0, t - 3), t)) or "（对话刚开始）"
            sc, raw = 0.0, []
            for ta, tb in ((ra["reply"], rb["reply"]), (rb["reply"], ra["reply"])):
                w = parse_winner(call_judge(key, JP.format(hist=hist, q=q, a=ta, b=tb)))
                if w is None:
                    w = "tie"
                raw.append(w)
                sc += {"a": 0.5, "b": 0.0, "tie": 0.25}[w]
                time.sleep(float(os.environ.get("JUDGE_SLEEP", "1.7")))
            detail.append(dict(did=ra["did"], turn=ra["turn"], raw=raw, score_a=sc))
            if (i + 1) % 10 == 0:
                print(f"{pair} {i+1}/{len(picked)} wr {sum(r['score_a'] for r in detail)/len(detail):.3f} "
                      f"{(time.time()-t0)/60:.1f}min", flush=True)
            if (i + 1) % 50 == 0:   # 周期落盘（R26：并行 rest 对 + 时间盒截断时保留部分读数；非判据变更）
                _bd = collections.defaultdict(list)
                for r in detail:
                    _bd[r["did"]].append(r["score_a"])
                _ks = sorted(_bd)
                _bt = []
                _r2 = random.Random(20261205)
                for _ in range(1000):
                    _s = [_r2.choice(_ks) for _ in range(len(_ks))]
                    _bt.append(sum(_bd[k][i] for k in _s for i in range(len(_bd[k]))) /
                               max(1, sum(len(_bd[k]) for k in _s)))
                _bt.sort()
                results[pair] = dict(win_rate_a=sum(r["score_a"] for r in detail) / len(detail),
                                     n=len(detail), n_dialogs=len(_ks),
                                     ci95=[_bt[int(0.025 * len(_bt))], _bt[int(0.975 * len(_bt))]],
                                     partial=True, n_total=len(picked))
                json.dump(dict(created=time.strftime("%F %T"), results=results),
                          open(a.out or f"{ROOT}/r2/results/r_h2_judge.json", "w"), ensure_ascii=False)
        wr = sum(r["score_a"] for r in detail) / max(1, len(detail))
        # bootstrap 95% CI（按对话重采样）
        by_dial = collections.defaultdict(list)
        for r in detail:
            by_dial[r["did"]].append(r["score_a"])
        keys = sorted(by_dial)
        boots = []
        rng2 = random.Random(20261205)
        for _ in range(1000):
            smp = [rng2.choice(keys) for _ in range(len(keys))]
            w = sum(by_dial[k][i] for k in smp for i in range(len(by_dial[k])))
            n = sum(len(by_dial[k]) for k in smp)
            boots.append(w / max(1, n))
        boots.sort()
        results[pair] = dict(win_rate_a=wr, n=len(detail), n_dialogs=len(keys),
                             ci95=[boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]],
                             pass_40=bool(wr >= 0.40), partial=False, detail=detail)
        json.dump(dict(created=time.strftime("%F %T"), results=results),
                  open(a.out or f"{ROOT}/r2/results/r_h2_judge.json", "w"), ensure_ascii=False)
        print(f"pair {pair}: wr={wr:.4f} n={len(detail)} "
              f"CI [{results[pair]['ci95'][0]:.3f},{results[pair]['ci95'][1]:.3f}]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "judge"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data", default=f"{ROOT}/r2/data/v3_test_v3.jsonl")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--conds", default="C0,C3f,C3p,C9,C7")
    ap.add_argument("--pairs", default="C7:C0")
    ap.add_argument("--max_points", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--c8_ckpt", default=f"{ROOT}/r2/runs/c8/ckpt_c8.pt")
    ap.add_argument("--c8_states", default=f"{ROOT}/r2/runs/c8/state_S.pt")
    ap.add_argument("--cls", default="", help="只评该类探针（profile/mid/update）")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ds = load_dialogs([a.data])
    if a.limit:
        ds = {k: ds[k] for k in sorted(ds)[:a.limit]}
    print(f"H2 {a.mode}: {len(ds)} dialogs", flush=True)
    if a.mode == "gen":
        tok = AutoTokenizer.from_pretrained(MP)
        model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16,
                                                      device_map={"": a.gpu}).eval()
        bank = json.load(open(f"{ROOT}/r2/data/probe_bank.json"))
        gen_mode(a, model, tok, ds, bank)
    else:
        judge_mode(a, ds)


if __name__ == "__main__":
    main()
