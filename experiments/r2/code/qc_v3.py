"""v3 数据 QC 与合并（PREREG_R2 §1：唯一允许的剔除规则，逐条记录）。
- 剔除：任一轮 user/assistant 空 或 截断后 <2 字；assistant 含 <think（生成侧已剥离，残留即剔除）。
- 核对：探针轮 user 必须等于计划问题；陈述轮必须含事实关键词（生成侧已保真，核对计数）。
- 产物：r2/data/v3_all.jsonl（train/val/test_v3 三文件）+ r2/data/qc_log.json + r2/results/r_v3_stats.json。
"""
import glob, json, time

ROOT = "/cache/zhangjing/samantha"

def main():
    paths = sorted(glob.glob(f"{ROOT}/r2/data/v3_short_s*.jsonl")) + sorted(glob.glob(f"{ROOT}/r2/data/v3_long_s*.jsonl"))
    split = json.load(open(f"{ROOT}/r2/data/split_v3.json"))
    ds = {}
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            ds[d["id"]] = d
    dropped, stmt_ok, stmt_fix, probe_ok = [], 0, 0, 0
    import collections
    stats = collections.Counter()
    by_split = collections.Counter()
    for did in sorted(ds):
        d = ds[did]
        bad = None
        for t in d["turns"]:
            if not t["user"].strip() or not t["assistant"].strip() or len(t["assistant"].strip()) < 2:
                bad = "empty/short turn"; break
            if "<think" in t["assistant"]:
                bad = "think residue"; break
        for pr in d["probes"]:
            if d["turns"][pr["turn"]]["user"] == pr["question"]:
                probe_ok += 1
            stats[(pr["cls"], pr["style"], pr["depth"])] += 1
        for f in d["facts"]:
            if f["cls"] in ("mid", "update"):
                u = d["turns"][f["turn"]]["user"]
                if f.get("key", "") and f["key"] in u:
                    stmt_ok += 1
                else:
                    stmt_fix += 1
        if bad:
            dropped.append(dict(id=did, reason=bad))
        else:
            sp = "test_v3" if did % 10 == 0 else ("val" if did % 10 == 5 else "train")
            by_split[sp] += 1
    kept = {did: d for did, d in ds.items() if did not in {x["id"] for x in dropped}}
    for sp in ("train", "val", "test_v3"):
        with open(f"{ROOT}/r2/data/v3_{sp}.jsonl", "w") as f:
            for did in sorted(kept):
                if (did % 10 == 0 and sp == "test_v3") or (did % 10 == 5 and sp == "val") or \
                   (did % 10 not in (0, 5) and sp == "train"):
                    f.write(json.dumps(kept[did], ensure_ascii=False) + "\n")
    ts = time.strftime("%F %T")
    log = dict(created=ts, n_total=len(ds), n_dropped=len(dropped), dropped=dropped,
               split_counts=dict(by_split), probe_turn_text_match=probe_ok,
               stmt_native=stmt_ok, stmt_replaced=stmt_fix,
               rule="PREREG_R2 §1：空轮/<2字/think 残留剔除；其余保留")
    json.dump(log, open(f"{ROOT}/r2/data/qc_log.json", "w"), ensure_ascii=False, indent=1)
    out = dict(created=ts, n_total=len(ds), n_dropped=len(dropped), split_counts=dict(by_split),
               probes_by_cls_style_depth={f"{k[0]}|{k[1]}|d{k[2]}": v for k, v in sorted(stats.items())},
               turn_counts=dict(short=sum(len(d["turns"]) for d in kept.values() if d["kind"] == "short"),
                                long=sum(len(d["turns"]) for d in kept.values() if d["kind"] == "long")),
               n_dialogs=dict(short=sum(1 for d in kept.values() if d["kind"] == "short"),
                              long=sum(1 for d in kept.values() if d["kind"] == "long")))
    json.dump(out, open(f"{ROOT}/r2/results/r_v3_stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
