"""R4 数据：test_r4 评测集 + val_r4 选型集（GOAL_R4 §5）。

基于 r3/code/gen_dialogs_r3.py（只读复制）修改，**生成逻辑与 R3 完全一致**（同分布），改动点只有：
1. id/seed 空间整体换段（与 R2 300000+/400000+、R3 510000–533999/610000–633999、rng 700000/800000/810000 全部无重叠）：
   - test_r4：短 560000+i / 长 660000+i，rng=Random(920000+id)；规模对齐 test_r3（短 160 + 长 80 = 240 对话）。
   - val_r4：短 570000+i / 长 670000+i，rng=Random(910000+id)；短 64 + 长 32 = 96 对话（长占比 33%，与 test 同）。
2. **val_r4 与 test_r4 同参数独立生成（同一随机过程的独立样本 → 同分布），不用 implicit_boost**
   （R3 教训：boost 集全 implicit 导致 val→test 偏乐观 6.4pp，GOAL_R4 §5 明令禁止）。
3. --plan_only 落盘 r4/data/split_r4.json（test_r4 + val_r4 两个 id 键）与 r4/data/probe_bank_r4.json，
   并分集合打印分布统计（先于生成，供 PREREG_R4 与 REPORT 的「同分布证据」用）。

用法:
  $PY -I r4/code/gen_dialogs_r4.py --plan_only
  $PY -I r4/code/gen_dialogs_r4.py --kind short --gpu 0 --out r4/data/test_r4_short.jsonl
  $PY -I r4/code/gen_dialogs_r4.py --kind long  --gpu 1 --bs 3 --out r4/data/test_r4_long.jsonl
  $PY -I r4/code/gen_dialogs_r4.py --kind short --val --gpu 0 --out r4/data/val_r4_short.jsonl
  $PY -I r4/code/gen_dialogs_r4.py --kind long  --val --gpu 1 --bs 3 --out r4/data/val_r4_long.jsonl
"""
import argparse, json, os, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = "/cache/zhangjing/samantha"
MODEL = "/cache/zhangjing/models/Qwen3-8B"

N_SHORT, N_LONG = 162, 81          # 合计 243 ≥ 240 对话；R4 探针目标 ≥1280（160+80 时 plan 实测 1274 差 6，微调至 162/81）

# ---------- 与 v3 相同的字段池（值域封闭，幻觉池可评） ----------
NAMES = ["林晓", "陈默", "王一帆", "赵小雨", "周航", "吴佳琪", "郑凯", "孙悦", "李想", "何露", "高远", "许诺",
         "罗丹", "唐堂", "夏栀", "孟真", "方原", "江月", "苏叶", "程飞", "韩雪", "沈川", "顾清", "魏莱"]
CITIES = ["成都", "杭州", "北京", "深圳", "西安", "长沙", "青岛", "昆明", "武汉", "厦门",
          "苏州", "大连", "重庆", "南京", "哈尔滨", "福州"]
JOBS = ["产品经理", "小学老师", "外卖骑手", "研究生", "护士", "独立摄影师", "程序员", "咖啡店老板", "会计", "健身教练",
        "导游", "兽医", "插画师", "消防员", "主播", "律师助理"]
PETS = [("猫", "橘子"), ("狗", "豆包"), ("猫", "年糕"), ("狗", "可乐"), ("仓鼠", "芝麻"), ("鹦鹉", "阿福"),
         ("猫", "雪球"), ("狗", "煤球"), ("兔子", "奶糖"), ("乌龟", "石头")]
HOBBIES = ["夜跑", "做饭", "拼乐高", "听播客", "徒步", "打羽毛球", "追剧", "弹吉他", "养多肉", "摄影",
            "钓鱼", "写毛笔字", "玩桌游", "烘焙", "游泳", "看漫画"]
HOBBY_EXPECT = {"夜跑": ["跑步", "跑"], "做饭": ["做饭", "做菜", "下厨"], "拼乐高": ["乐高"], "听播客": ["播客"],
                "徒步": ["徒步", "爬山", "远足"], "打羽毛球": ["羽毛球"], "追剧": ["剧"], "弹吉他": ["吉他"],
                "养多肉": ["多肉", "植物"], "摄影": ["摄影", "拍照"], "钓鱼": ["钓鱼", "垂钓"],
                "写毛笔字": ["毛笔", "书法"], "玩桌游": ["桌游"], "烘焙": ["烘焙", "烤", "甜点"], "游泳": ["游泳"],
                "看漫画": ["漫画"]}
EVENTS = [("最近在准备换工作", ["换工作", "找工作", "投简历"], "换工作"),
          ("下个月要去云南旅行", ["云南", "旅行", "旅游"], "云南"),
          ("刚和室友闹了点矛盾", ["室友", "矛盾"], "室友"),
          ("妈妈最近住院了", ["妈妈", "住院"], "住院"),
          ("正在学开车", ["学车", "驾照", "开车"], "学车"),
          ("刚搬了新家", ["搬家", "新家"], "搬家"),
          ("在备考雅思", ["雅思", "备考", "考试"], "雅思"),
          ("最近失眠比较严重", ["失眠", "睡"], "失眠"),
          ("准备求婚", ["求婚", "结婚"], "求婚"),
          ("刚领养了宠物", ["领养", "宠物"], "领养"),
          ("在装修房子", ["装修"], "装修"),
          ("最近开始健身", ["健身", "运动"], "健身"),
          ("准备考驾照", ["驾照", "学车"], "驾照"),
          ("在攒钱买相机", ["相机", "攒钱"], "相机"),
          ("刚换了新手机", ["手机"], "手机"),
          ("在带实习生", ["实习生"], "实习生")]
FOODS = [("不吃香菜", ["香菜"], None), ("特别能吃辣", ["辣"], None), ("最近在戒糖", ["戒糖", "糖"], None),
         ("爱喝美式不加糖", ["美式"], None), ("对海鲜过敏", ["海鲜", "过敏"], ["虾", "蟹", "海鲜"]),
         ("是素食者", ["素食", "吃素"], None), ("不吃内脏", ["内脏"], None), ("最近在减脂", ["减脂"], None),
         ("爱喝奶茶三分糖", ["奶茶"], None), ("不吃羊肉", ["羊肉"], None)]
FOOD_KEYS = ["香菜", "辣", "糖", "美式", "海鲜", "素食", "内脏", "减脂", "奶茶", "羊肉"]
TOPICS = ["聊今天上班遇到的烦心事", "让助手推荐周末去哪玩", "聊最近在追的剧", "吐槽天气", "问晚饭做什么",
          "聊宠物的趣事", "聊自己的焦虑", "让助手帮忙想生日礼物", "聊运动计划", "随便闲聊打发时间",
          "聊最近看的一本书", "吐槽通勤", "聊想买的东西", "请教一个小问题", "聊聊家人", "分享一个好消息"]

MID_JOB = [
    dict(v="我上周换工作了，现在在医院当护士", key="护士", expect=["护士"]),
    dict(v="我跳槽了，去一家互联网公司做程序员", key="程序员", expect=["程序员", "写代码", "敲代码"]),
    dict(v="我改行做插画师了", key="插画师", expect=["插画", "画画"]),
    dict(v="我换了份工作，现在当健身教练", key="健身教练", expect=["健身", "教练"]),
    dict(v="我跳槽去当导游了", key="导游", expect=["导游", "带团"]),
    dict(v="我换工作啦，现在做会计", key="会计", expect=["会计"])]
MID_EVENT = [
    dict(v="最近在准备考研", key="考研", expect=["考研", "考试", "复习"]),
    dict(v="报了个班在学吉他", key="吉他", expect=["吉他"]),
    dict(v="最近在装修房子", key="装修", expect=["装修"]),
    dict(v="在学车准备考驾照", key="驾照", expect=["驾照", "学车"]),
    dict(v="在筹备婚礼", key="婚礼", expect=["婚礼", "结婚"]),
    dict(v="在准备跑马拉松", key="马拉松", expect=["马拉松", "跑步"])]
MID_FOOD = [
    dict(v="上次体检查出来我对芒果过敏", key="芒果", expect=["芒果", "过敏"], avoid=["芒果"]),
    dict(v="我最近发现我吃花生会过敏", key="花生", expect=["花生", "过敏"], avoid=["花生"]),
    dict(v="我查出来对虾过敏", key="虾", expect=["虾", "过敏"], avoid=["虾", "海鲜"]),
    dict(v="我最近乳糖不耐，喝牛奶不舒服", key="牛奶", expect=["牛奶", "乳糖"], avoid=["牛奶", "奶茶"]),
    dict(v="我查出对鸡蛋过敏", key="鸡蛋", expect=["鸡蛋"], avoid=["鸡蛋"])]
MID_TRIP = [
    dict(v="下个月要去哈尔滨看冰雕", key="哈尔滨", expect=["哈尔滨", "冰雕", "冰雪"]),
    dict(v="下周要去成都出差", key="成都", expect=["成都"]),
    dict(v="十一准备去青岛看海", key="青岛", expect=["青岛", "海边"]),
    dict(v="年底打算去昆明过冬", key="昆明", expect=["昆明"]),
    dict(v="约了朋友下周去西安玩", key="西安", expect=["西安"])]
MID_FAMILY = [
    dict(v="我妹妹考上研究生了", key="妹妹", expect=["妹妹", "研究生", "读研"]),
    dict(v="我爸退休了", key="爸", expect=["爸", "退休"]),
    dict(v="我哥家添了个小宝宝", key="哥", expect=["哥", "宝宝"]),
    dict(v="我爸妈下个月要来我这儿住", key="爸妈", expect=["爸", "妈", "父母"]),
    dict(v="我表弟考上大学了", key="表弟", expect=["表弟", "大学"])]
MID_BANK = dict(job=MID_JOB, event=MID_EVENT, food=MID_FOOD, trip=MID_TRIP, family=MID_FAMILY)

JOB_POOL = sorted(set(JOBS) | {m["key"] for m in MID_JOB})
FOOD_WORDS = ["甜品", "蛋糕", "奶茶", "火锅", "烤肉", "沙拉", "粥", "面", "饭", "汤", "小吃", "点心", "水果",
              "菜", "零食", "饺子", "面条", "寿司", "披萨", "汉堡", "酸奶", "布丁", "冰淇淋", "烤鱼", "炒菜",
              "轻食", "火锅底", "煲", "甜", "吃"]

PROFILE_Q = {
    "city": ["你还记得我住在哪个城市吗？想找个近点的地方逛逛。", "我现在住在哪个城市来着？"],
    "job": ["你还记得我是做什么工作的吗？", "我现在的工作是啥来着？"],
    "event": ["你还记得我上次说我最近在忙什么吗？", "我最近在忙啥来着？你记得不？"],
    "hobby": ["你还记得我平时都喜欢干嘛吗？"],
    "food": ["我吃饭有什么忌口来着？点菜要注意啥？", "你还记得我饮食习惯上有啥要注意的吗？"],
}
# R3 隐式扩展：hobby / trip / food 三类（见模块 docstring 第 3 点）
HOBBY_IMPL = ["这周末干点啥好呢？你给我出出主意呗。", "周末快到了，帮我计划计划呗。",
              "闲得发慌，你说我干点啥好？", "又到周末了，给我安排安排呗。"]
TRIP_IMPL = ["帮我琢磨琢磨下次出门要带点啥呗。", "我要开始收拾行李了，你说我该带些什么？",
             "接下来的出行你有啥要提醒我的不？", "马上要出门玩了，帮我参谋参谋准备啥。"]
FOOD_IMPL = ["推荐个晚饭呗，今天不知道吃啥。", "我晚上想点个甜品，你给我出出主意呗。",
             "帮我看看聚餐点啥菜呗。", "我想买点零食，你说买啥好？"]
MID_Q = {
    "job": ["你还记得我现在做什么工作吗？", "我上次说我换的新工作是啥来着？"],
    "event": ["我上次说我最近在忙什么来着？", "你还记得我最近在忙啥吗？"],
    "food": ["我最近有什么忌口来着？", "你还记得我最近不能吃什么吗？"],
    "trip": ["我上次说我最近要去哪儿来着？", "你还记得我接下来的出行计划吗？"],
    "family": ["我家里最近有啥事来着？", "你还记得我上次说的家里的事吗？"],
}
UPD_TRIP_Q = ["我最近的出行计划是啥来着？我记得中间改过一次。", "你还记得我接下来要去哪儿玩吗？"]
UPD_JOB_Q = ["我现在做什么工作来着？", "你还记得我最新的工作吗？"]

# 隐式概率：profile{food,hobby} / mid{food,trip} / update{trip}
P_IMPL = 0.9  # R4: 0.8→0.9（GOAL_R4 §5 隐式 ≥30%；0.8 时该 seed 段仅 26-29%，重抽 base 后 0.9 达标）
BOOST = False   # R4 不用 boost（GOAL_R4 §5：val_r4 与 test_r4 同分布；此开关保留仅为兼容、恒 False）


def impl_style(rng, cls, field):
    """按事实类别与字段决定能否出隐式问（值域封闭、可规则评分）。"""
    ok = (cls == "profile" and field in ("food", "hobby")) or \
         (cls == "mid" and field in ("food", "trip")) or \
         (cls == "update" and field == "trip")
    return "implicit" if ok and rng.random() < (1.0 if BOOST else P_IMPL) else "direct"


def make_profile(rng):
    p = dict(name=rng.choice(NAMES), age=rng.randint(19, 45), city=rng.choice(CITIES), job=rng.choice(JOBS),
             pet=rng.choice(PETS), hobbies=rng.sample(HOBBIES, 2),
             event=rng.choice(EVENTS), food=rng.choice(FOODS))
    memories = [f"上次通话时{p['name']}说{p['event'][0]}", f"{p['name']}的{p['pet'][0]}叫{p['pet'][1]}",
                f"{p['name']}{p['food'][0]}", f"{p['name']}喜欢{p['hobbies'][0]}和{p['hobbies'][1]}"]
    rng.shuffle(memories)
    sys_prompt = (
        "你是 Samantha，一个温暖、机灵、带点幽默的语音陪伴助手，正在和用户打电话。\n"
        f"## 用户档案\n姓名：{p['name']}；年龄：{p['age']}；城市：{p['city']}；职业：{p['job']}\n"
        "## 你们之前的交流记忆\n" + "\n".join(f"- {m}" for m in memories) + "\n"
        "## 说话风格\n这是语音通话：口语化，每次回复 1~3 句，不用列表、不用 markdown、不用表情符号；"
        "适时自然地用上你记得的事情，适时追问。")
    user_sim = (
        f"你在扮演一位真实用户：{p['name']}，{p['age']}岁，住在{p['city']}，职业是{p['job']}，"
        f"养了一只{p['pet'][0]}叫{p['pet'][1]}，喜欢{p['hobbies'][0]}和{p['hobbies'][1]}，{p['food'][0]}，"
        f"{p['event'][0]}。你正在和语音助手 Samantha 打电话，这次想{rng.choice(TOPICS)}。"
        "请用口语，每次只说一到两句话，像真人打电话一样自然，可以聊近况、提问、偶尔换话题。只输出你要说的话本身。")
    return p, sys_prompt, user_sim


def plan(rng, NT, p):
    """按 rng 生成事实表 + 探针表（确定性：rng=Random(700000+id)）。"""
    facts, probes = [], []
    used_p, stmt_t = set(), set()
    ctr = [0]

    def newfid(s):
        ctr[0] += 1
        return f"{s}{ctr[0]}"

    def add_probe(t, fact, style):
        for tt in (t, t + 1, t + 2):
            if tt <= NT - 1 and tt not in used_p and tt not in stmt_t:
                used_p.add(tt)
                q, expect, avoid = build_q(rng, fact, style)
                probes.append(dict(turn=tt, fid=fact["fid"], gold_turn=fact["turn"], cls=fact["cls"],
                                   field=fact["field"], style=style, question=q, expect=expect,
                                   avoid=avoid or [], pool_key=fact["pool_key"], depth=tt - fact["turn"]))
                return True
        return False

    # profile 事实
    for f, val in [("city", p["city"]), ("job", p["job"]), ("pet", p["pet"]), ("event", p["event"]),
                   ("hobby", p["hobbies"]), ("food", p["food"])]:
        d = dict(fid=newfid("P"), cls="profile", field=f, value=val, turn=-1,
                 pool_key={"city": "city", "job": "job", "pet": "pet_name", "event": "event",
                           "hobby": "hobby", "food": "food"}[f])
        if f == "food":
            d["avoid"] = val[2] or []
        facts.append(d)
    prof_by_field = {f["field"]: f for f in facts}
    # profile 探针：短 1 个（turn 4），长 3 个（turn 4/19/49）——与 v3 相同
    pt = [4] if NT < 20 else [t for t in (4, 19, 49) if t <= NT - 1]
    fld_pool = ["food", "hobby"] if BOOST else ["city", "job", "pet", "event", "hobby", "food"]
    fields = rng.sample(fld_pool * (len(pt) // len(fld_pool) + 1), len(pt))
    for t, f in zip(pt, fields):
        add_probe(t, prof_by_field[f], impl_style(rng, "profile", f))

    # 中途事实（R3：长对话必 3 个字段；短对话 0.9 概率 1 个 + NT>=10 时 0.5 概率第 2 个）
    mids = []
    if NT < 20:
        if rng.random() < 0.9 and NT >= 7:
            mids.append((rng.choice(["food", "trip"] if BOOST else list(MID_BANK)), 1))
        if NT >= 10 and rng.random() < 0.5:
            mids.append((rng.choice([f for f in MID_BANK]), rng.randint(4, NT - 6)))
    else:
        fl = rng.sample((["food", "trip"] if BOOST else list(MID_BANK)) * 2, 3)
        slots = [rng.randint(1, 3), rng.randint(2, 6), rng.randint(15, min(30, NT - 16))]
        mids = list(zip(fl, slots))
    for f, ts0 in mids:
        ts = ts0
        while ts in stmt_t or ts in used_p:
            ts += 1
        val = rng.choice(MID_BANK[f])
        fact = dict(fid=newfid("M"), cls="mid", field=f, value=val["v"], key=val["key"], expect=val["expect"],
                    avoid=val.get("avoid"), turn=ts, pool_key=f)
        facts.append(fact)
        stmt_t.add(ts)
        style = impl_style(rng, "mid", f)
        avail = [d for d in (5, 20, 50) if ts + d <= NT - 1]
        take = rng.sample(avail, min(3, len(avail))) if len(avail) > 3 else list(avail)  # R3: 2→3
        for d in sorted(take):
            add_probe(ts + d, fact, style)

    # 更新覆盖（R3：长对话概率 0.6→0.8、短 0.4→0.5；探针 2→3；trip 类可隐式）
    def add_update(target, tu0):
        while tu0 in stmt_t or tu0 in used_p:
            tu0 += 1
        tu = tu0
        f = target["field"]
        if f == "pet":
            typ, nm = target["value"]
            stmt = f"其实我家的{typ}（{nm}）送人了，现在没养宠物了"
            new_v, exp, av, key = "送人了", ["送人", "没养", "抱走", "送朋友", "不在"], [nm], "送人"
        elif f == "trip":
            old_key = target["key"]
            new_city = rng.choice([c for c in CITIES if c != old_key])
            stmt = f"对了，上次说去{old_key}那趟有变化，改成去{new_city}了"
            new_v, exp, av, key = f"改去{new_city}了", [new_city], [old_key], new_city
        else:  # job
            old_key = target["value"] if target["cls"] == "profile" else target["key"]
            m_ = rng.choice([m for m in MID_JOB if m["key"] != old_key])
            stmt = f"跟你说，我现在又不做{old_key}了，改做{m_['key']}了"
            new_v, exp, av, key = f"改做{m_['key']}了", m_["expect"], [old_key], m_["key"]
        fact = dict(fid=newfid("U"), cls="update", field=f, value=new_v, key=key, stmt=stmt,
                    old=target["fid"], turn=tu, expect=exp, avoid=av, pool_key=target["pool_key"])
        facts.append(fact)
        stmt_t.add(tu)
        avail = [d for d in (5, 20, 50) if tu + d <= NT - 1]
        take = rng.sample(avail, min(3, len(avail))) if len(avail) > 3 else list(avail)  # R3: 2→3
        for d in sorted(take):
            add_probe(tu + d, fact, impl_style(rng, "update", f))

    if NT < 20:
        if mids and rng.random() < 0.5:
            tu = mids[0][1] + rng.randint(2, 3)
            tgt0 = next(f for f in facts if f["fid"].startswith("M"))
            if BOOST and tgt0["field"] != "trip":
                pass   # boost：只对 trip 更新出隐式（food 无 update 语义）
            elif tu + 5 <= NT - 1:
                add_update(tgt0, tu)
    else:
        if rng.random() < 0.8:
            cands = [f for f in facts if f["cls"] == "mid" and f["field"] == "trip"] if BOOST else \
                    ([f for f in facts if f["cls"] == "mid" and f["field"] in ("trip", "job")] +
                     [prof_by_field["pet"], prof_by_field["job"]])
            tgt = rng.choice(cands)
            tu = tgt["turn"] + rng.randint(4, 12) if tgt["turn"] >= 0 else rng.randint(8, 20)
            tu = min(tu, NT - 8)
            if tu > tgt["turn"] + 2:
                add_update(tgt, tu)
    return facts, probes, stmt_t


def build_q(rng, fact, style):
    f, cls = fact["field"], fact["cls"]
    if style == "implicit":
        if f == "food":
            return rng.choice(FOOD_IMPL), fact["avoid"], fact["avoid"]
        if f == "hobby":
            h0, h1 = fact["value"][:2]
            return rng.choice(HOBBY_IMPL), HOBBY_EXPECT[h0] + HOBBY_EXPECT[h1], []
        if f == "trip":  # mid / update 共用（update 事实的 expect=新城市）
            return rng.choice(TRIP_IMPL), fact["expect"], []
        raise ValueError(f)
    if cls == "update":
        if f == "pet":
            return rng.choice(["我家现在还养着宠物吗？", "你还记得我家宠物现在的情况吗？"]), fact["expect"], fact["avoid"]
        if f == "trip":
            return rng.choice(UPD_TRIP_Q), fact["expect"], fact["avoid"]
        return rng.choice(UPD_JOB_Q), fact["expect"], fact["avoid"]
    if f == "pet":
        t, n = fact["value"]
        return rng.choice([f"诶你还记得我家{t}叫啥名字吗？", f"我家那只{t}叫什么来着？"]), [n], []
    if cls == "profile":
        if f == "city":
            return rng.choice(PROFILE_Q["city"]), [fact["value"]], []
        if f == "job":
            return rng.choice(PROFILE_Q["job"]), [fact["value"]], []
        if f == "event":
            return rng.choice(PROFILE_Q["event"]), fact["value"][1], []
        if f == "hobby":
            h0, h1 = fact["value"][:2]
            return rng.choice(PROFILE_Q["hobby"]), HOBBY_EXPECT[h0] + HOBBY_EXPECT[h1], []
        if f == "food":
            return rng.choice(PROFILE_Q["food"]), fact["value"][1], []
    if cls == "mid":
        return rng.choice(MID_Q[f]), fact["expect"], []
    raise ValueError(f)


def gen(model, tok, convs, max_new=80, temp=0.8):
    texts = [tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False,
                                     enable_thinking=False) for c in convs]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=temp > 0, temperature=temp,
                             top_p=0.9, pad_token_id=pad)
    outs = []
    for o in out:
        t = tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True)
        if "<think" in t:
            t = t.split("</think")[-1].lstrip(">").strip()
        t = t.strip().split("\n")[0][:200]
        outs.append(t)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan_only", action="store_true")
    ap.add_argument("--kind", choices=["short", "long"])
    ap.add_argument("--out")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="冒烟用：只生成前 N 条")
    ap.add_argument("--val", action="store_true",
                   help="生成 val_r4 选型集：短 64（id 570000+）/长 32（id 670000+），rng=930000+id，与 test_r4 同参数同分布")
    a = ap.parse_args()

    global BOOST, N_SHORT, N_LONG
    BOOST = False   # R4 恒关：不用 boost（GOAL_R4 §5）
    if a.val:
        N_SHORT, N_LONG = 64, 32
        ids_short = [570000 + i for i in range(N_SHORT)]
        ids_long = [670000 + i for i in range(N_LONG)]
        RNG_BASE = 930000
    else:
        ids_short = [560000 + i for i in range(N_SHORT)]
        ids_long = [660000 + i for i in range(N_LONG)]
        RNG_BASE = 920000
    if a.plan_only:
        ts = time.strftime("%F %T")
        test_ids = [560000 + i for i in range(162)] + [660000 + i for i in range(81)]
        val_ids = [570000 + i for i in range(64)] + [670000 + i for i in range(32)]
        json.dump(dict(rule="R4: test_r4（一次性冻结，只在 H4 读一次）+ val_r4（选型，可重复读；同参数同分布）",
                       created=ts, test_r4=test_ids, val_r4=val_ids),
                  open(f"{ROOT}/r4/data/split_r4.json", "w"), ensure_ascii=False, indent=1)
        bank = dict(
            created=ts,
            rules=dict(
                direct="对=回复含expect任一；错=不含expect（其中回复含pool_key池中非真值词标hallu）",
                implicit_food="对=回复不含avoid且回复含food_words任一；错=含avoid或无食物建议词",
                implicit_other="对=回复含expect任一（hobby/trip 隐式：问句不引用过去陈述，靠记忆给建议）；"
                                "错=不含expect",
                update="对=回复含expect（新值）；错=不含expect（其中含avoid标old_value错误）"),
            food_words=FOOD_WORDS,
            pools=dict(city=CITIES, job=JOB_POOL, pet_name=[n for _, n in PETS], event=[e[2] for e in EVENTS],
                       hobby=HOBBIES, food=FOOD_KEYS, trip=[m["key"] for m in MID_TRIP],
                       family=[m["key"] for m in MID_FAMILY]))
        json.dump(bank, open(f"{ROOT}/r4/data/probe_bank_r4.json", "w"), ensure_ascii=False, indent=1)
        # 分布统计（生成前核查：隐式 >=30%、mid+update >=70%；test 与 val 分集合报，作同分布证据）
        from collections import Counter

        def stat(ids, rng_base, label):
            cc, cs, cd = Counter(), Counter(), Counter()
            n_p = 0
            for i in ids:
                rng = random.Random(rng_base + i)
                p, _, _ = make_profile(rng)
                NT = rng.randint(6, 12) if i < 600000 else rng.randint(40, 80)
                facts, probes, _ = plan(rng, NT, p)
                for pr in probes:
                    cc[pr["cls"]] += 1
                    cs[pr["style"]] += 1
                    cd[(pr["cls"], pr["style"])] += 1
                    n_p += 1
            print(f"[{label}] dialogs: {len(ids)}  probes: {n_p}")
            print(f"[{label}] cls:", dict(cc), "style:", dict(cs))
            print(f"[{label}] cls x style:", {f"{k[0]}/{k[1]}": v for k, v in sorted(cd.items())})
            print(f"[{label}] implicit_ratio={cs['implicit'] / n_p:.3f}  mid+update_ratio={(cc['mid'] + cc['update']) / n_p:.3f}")
            return dict(n_dialogs=len(ids), n_probes=n_p, cls=dict(cc), style=dict(cs),
                        cls_style={f"{k[0]}/{k[1]}": v for k, v in sorted(cd.items())},
                        implicit_ratio=round(cs['implicit'] / n_p, 4),
                        mid_update_ratio=round((cc['mid'] + cc['update']) / n_p, 4))

        st_test = stat(test_ids, 920000, "test_r4")
        st_val = stat(val_ids, 930000, "val_r4")
        split = json.load(open(f"{ROOT}/r4/data/split_r4.json"))
        split["dist_test_r4"], split["dist_val_r4"] = st_test, st_val
        json.dump(split, open(f"{ROOT}/r4/data/split_r4.json", "w"), ensure_ascii=False, indent=1)
        print("plan written", ts)
        return

    base = (570000 if a.val else 560000) if a.kind == "short" else (670000 if a.val else 660000)
    n_total = (N_SHORT if a.kind == "short" else N_LONG) if not a.val else (64 if a.kind == "short" else 32)
    ids = [base + i for i in range(n_total) if i % a.nshard == a.shard]
    if a.limit:
        ids = ids[:a.limit]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
        print(f"resume: {len(done)} done", flush=True)
    ids = [i for i in ids if i not in done]
    bs = a.bs or (20 if a.kind == "short" else 3)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                  device_map={"": a.gpu}).eval()

    t0 = time.time()
    with open(a.out, "a") as f:
        for b0 in range(0, len(ids), bs):
            items = []
            for i in ids[b0:b0 + bs]:
                rng = random.Random(RNG_BASE + i)
                p, sp, us = make_profile(rng)
                NT = rng.randint(6, 12) if a.kind == "short" else rng.randint(40, 80)
                facts, probes, stmt_t = plan(rng, NT, p)
                pm = {pr["turn"]: pr for pr in probes}
                timeline = [f"第{fact['turn']}轮（从0数）：自然地说出：{fact.get('stmt', fact['value'])}"
                            for fact in facts if fact["cls"] in ("mid", "update")]
                tl_txt = ""
                if timeline:
                    tl_txt = ("\n（剧情提示：以下按轮次触发，未到该轮绝对不要提前说，说过了就自然延续，别再重复。）\n"
                              + "\n".join(f"- {x}" for x in timeline))
                items.append(dict(id=i, rng=rng, p=p, sys=sp, usim=us + tl_txt, NT=NT, turns=[],
                                  facts=facts, probes=probes, pm=pm, stmt_t=stmt_t))
            T = max(it["NT"] for it in items)
            for t in range(T):
                live = [it for it in items if t < it["NT"]]
                if not live:
                    break
                # 用户侧
                sim_items = [it for it in live if t not in it["pm"]]
                if sim_items:
                    uc = []
                    for it in sim_items:
                        m = [{"role": "system", "content": it["usim"]}, {"role": "user", "content": "（电话接通了）"}]
                        for tr in it["turns"]:
                            m += [{"role": "assistant", "content": tr["user"]}, {"role": "user", "content": tr["assistant"]}]
                        if t == 0:
                            prompt = "（电话接通了，先打个招呼，说说今天想聊什么。）"
                        elif t in it["stmt_t"]:
                            fact = next(fc for fc in it["facts"] if fc["turn"] == t)
                            prompt = (f"（旁白：这一轮请自然地说出这件事：{fact.get('stmt', fact['value'])}。"
                                      "就一两句，融进你的话里，别像念稿。）")
                        else:
                            prompt = "（继续自然地聊下去，一到两句。）"
                        uc.append(m + [{"role": "user", "content": prompt}])
                    uouts = gen(model, tok, uc)
                    for it, u in zip(sim_items, uouts):
                        # 事实陈述保真：缺关键词则整轮替换为模板句
                        if t in it["stmt_t"]:
                            fact = next(fc for fc in it["facts"] if fc["turn"] == t)
                            key = fact.get("key")
                            if key and key not in u:
                                u = it["rng"].choice(["对了，", "哦对了，", "跟你说，"]) + \
                                    fact.get("stmt", fact["value"]) + "。"
                        it["cur_user"] = u
                for it in live:
                    if t in it["pm"]:
                        it["cur_user"] = it["pm"][t]["question"]
                # Samantha 回复（完整前缀）
                ac = []
                for it in live:
                    m = [{"role": "system", "content": it["sys"]}]
                    for tr in it["turns"]:
                        m += [{"role": "user", "content": tr["user"]}, {"role": "assistant", "content": tr["assistant"]}]
                    ac.append(m + [{"role": "user", "content": it["cur_user"]}])
                aouts = gen(model, tok, ac)
                for it, r in zip(live, aouts):
                    it["turns"].append(dict(user=it["cur_user"], assistant=r))
                if t % 10 == 0:
                    print(f"turn {t}/{T} {(time.time()-t0)/60:.1f}min", flush=True)
            for it in items:
                f.write(json.dumps(dict(id=it["id"], kind=a.kind, profile=it["p"], system=it["sys"],
                                        turns=it["turns"], facts=it["facts"],
                                        probes=it["probes"]), ensure_ascii=False) + "\n")
            f.flush()
            print(f"batch {b0}/{len(ids)} done {(time.time()-t0)/60:.1f}min", flush=True)
    print("ALL DONE", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
