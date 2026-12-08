"""v3 计划分布体检（纯 CPU，无模型读数）：探针数量/深度/类别/字段、陈述轮冲突。"""
import random, sys, collections
sys.path.insert(0, "/cache/zhangjing/samantha/r2/code")
from gen_dialogs_v3 import make_profile, plan

def run(kind, base, n):
    NTf = (lambda r: r.randint(6, 12)) if kind == "short" else (lambda r: r.randint(40, 80))
    cnt = collections.Counter(); depth = collections.Counter(); cls = collections.Counter()
    style = collections.Counter(); npb = []; nmid = []; nupd = []
    bad = []
    for i in range(n):
        did = base + i
        rng = random.Random(700000 + did)
        p, _, _ = make_profile(rng)
        NT = NTf(rng)
        facts, probes, stmt_t = plan(rng, NT, p)
        pm = [pr["turn"] for pr in probes]
        if len(pm) != len(set(pm)):
            bad.append((did, "probe turn dup"))
        if any(t < 0 or t > NT - 1 for t in pm):
            bad.append((did, "probe turn out of range"))
        # 更新类探针必须在更新轮之后；中途探针在陈述轮之后
        fmap = {f["fid"]: f for f in facts}
        for pr in probes:
            f = fmap[pr["fid"]]
            if pr["turn"] <= f["turn"] and f["turn"] >= 0:
                bad.append((did, f"probe before stmt {pr['fid']}"))
            cnt["probes"] += 1; depth[pr["depth"]] += 1; cls[pr["cls"]] += 1; style[pr["style"]] += 1
        npb.append(len(probes)); nmid.append(sum(1 for f in facts if f["cls"] == "mid"))
        nupd.append(sum(1 for f in facts if f["cls"] == "update"))
    import statistics as st
    print(f"== {kind} n={n} NT分布均值 implicit见style")
    print(f" probes 总数={cnt['probes']} 均值/对话={cnt['probes']/n:.2f} (min {min(npb)} max {max(npb)})")
    print(f" mid事实均值={st.mean(nmid):.2f} update均值={st.mean(nupd):.2f}")
    print(f" cls={dict(cls)} style={dict(style)} depth={dict(sorted(depth.items()))}")
    print(f" bad={bad[:10]} 共{len(bad)}")

run("short", 300000, 1600)
run("long", 400000, 600)
# test_v3 子集单独看（探针点名最多的切片）
for kind, base, n in [("short", 300000, 1600), ("long", 400000, 600)]:
    NTf = (lambda r: r.randint(6, 12)) if kind == "short" else (lambda r: r.randint(40, 80))
    c = collections.Counter()
    for i in range(n):
        did = base + i
        if did % 10 != 0:
            continue
        rng = random.Random(700000 + did)
        p, _, _ = make_profile(rng)
        NT = NTf(rng)
        facts, probes, _ = plan(rng, NT, p)
        for pr in probes:
            c[(pr["cls"], pr["depth"])] += 1
    print(f"test_v3 {kind}: {dict(sorted(c.items()))}")
