// KVPP showcase —— 全部数字来自已冻结的实测 json，不含任何估算或编造值。
// 来源：
//   r2/results/r_p3_stream_b0.json   （R2，B0 常数槽 + c0_cache / c0_full 参照，同一张 RTX 4090）
//   r3/results/r_p3_r3.json          （R3，B0 + 外挂检索，含 autograd 开销，见 REPORT_R4 §5 口径声明）
//   r4/results/r_p4_r4_k5.json       （R4，k=5 主推臂 + 同次 c0cache 参照，no_grad 口径）
//   r4/results/r_v1_*_tr4.json       （R4 H4 记忆读数，test_r4 1290 探针只读一次）
window.KVPP = {
  meta: {
    gpu: "NVIDIA GeForce RTX 4090",
    base: "Qwen3-8B (no-thinking, greedy)",
    blockBudgetMs: 200,      // ASR 块预算
    ttsPerTurnS: 15.75,      // TTS 播放时长/轮，写入侧必须藏进这里
    oomGib: 19.43            // r_p3_stream_b0.json depth200 c0_full mem_gib —— 实测最高占用
  },

  // ---- 深度扫档：TTFT（说完后首 token，ms） ----
  // R2 口径（no_grad，纯常数槽，无检索）：r_p3_stream_b0.json rows[].b0 / .c0_cache / .c0_full
  r2: {
    source: "r2/results/r_p3_stream_b0.json",
    slope: { b0: -0.005074805438791199, c0_cache: 0.084354233745182 },
    blockByDepth: { b0: { d30: 47.66, d200: 45.38 }, c0_cache: { d30: 44.41, d200: 73.25 } },
    rows: [
      // tag, turn(深度), B0 ttft/kv/mem, c0_cache ttft/kv/mem, c0_full ttft/mem
      { tag: "L128",        turn: 13,  b0: { ttft: 45.5, kv: 273,  mem: 15.40 }, c0c: { ttft: 59.2, kv: 1612,  mem: 15.69 }, c0f: { ttft: 196,  mem: 15.71 } },
      { tag: "r1_port_d30", turn: 30,  b0: { ttft: 45.3, kv: 191,  mem: 15.40 }, c0c: { ttft: 46.7, kv: 2701,  mem: 15.97 }, c0f: { ttft: 297,  mem: 15.98 } },
      { tag: "L64",         turn: 64,  b0: { ttft: 57.0, kv: 245,  mem: 15.40 }, c0c: { ttft: 47.0, kv: 5974,  mem: 16.73 }, c0f: { ttft: 729,  mem: 16.75 } },
      { tag: "L8",          turn: 77,  b0: { ttft: 53.0, kv: 156,  mem: 15.40 }, c0c: { ttft: 45.7, kv: 5715,  mem: 16.70 }, c0f: { ttft: 705,  mem: 16.70 } },
      { tag: "L16",         turn: 77,  b0: { ttft: 46.1, kv: 157,  mem: 15.40 }, c0c: { ttft: 47.8, kv: 6176,  mem: 16.80 }, c0f: { ttft: 766,  mem: 16.81 } },
      { tag: "L32",         turn: 77,  b0: { ttft: 45.1, kv: 211,  mem: 15.40 }, c0c: { ttft: 60.2, kv: 7664,  mem: 17.15 }, c0f: { ttft: 971,  mem: 17.16 } },
      { tag: "depth200",    turn: 199, b0: { ttft: 47.6, kv: 172,  mem: 15.40 }, c0c: { ttft: 78.1, kv: 17294, mem: 19.43 }, c0f: { ttft: 2511, mem: 19.44 } }
    ]
  },

  // R4 口径（no_grad，B0 + 检索 k=5，主推臂）：r_p4_r4_k5.json
  // partial = 说话期用 partial-ASR 文本提前检索；critpath = 说完后从零检索
  r4k5: {
    source: "r4/results/r_p4_r4_k5.json",
    rows: [
      { turn: 5,   partial: 63.2, critpath: 111.6, blockMean: 48.5, blockMax: 49.5, mem: 17.61, c0cTtft: 48.3, c0cPreTok: 539 },
      { turn: 30,  partial: 77.4, critpath: 150.0, blockMean: 46.9, blockMax: 47.3, mem: 17.66, c0cTtft: 50.5, c0cPreTok: 2487 },
      { turn: 80,  partial: 62.2, critpath: 182.6, blockMean: 48.8, blockMax: 50.7, mem: 17.69, c0cTtft: 48.7, c0cPreTok: 6663 },
      { turn: 130, partial: 62.4, critpath: 261.8, blockMean: 48.7, blockMax: 52.2, mem: 17.82, c0cTtft: 57.5, c0cPreTok: 10771 },
      { turn: 199, partial: 75.6, critpath: 269.1, blockMean: 48.2, blockMax: 50.6, mem: 17.99, c0cTtft: 77.1, c0cPreTok: 17101 }
    ],
    saturatedSlopeMsPerTurn: -0.011,   // d30→d199 饱和段，REPORT_R4 §7 判据 4
    thresholdMs: 78,                   // 判据线（R2 同卡 c0_cache N=200 上取整）
    indexWriteMsPerTurn: 4.4,          // 写入侧建索引，≪ TTS 15.75s
    k: 5, K: 50
  },

  // R3 口径（无 no_grad，含 autograd 建图开销 ~25%，不与 R2/R4 直接互比）
  r3: {
    source: "r3/results/r_p3_r3.json",
    rows: [
      { turn: 30,  partial: 57.1, critpath: 187.2, mem: 21.5 },
      { turn: 199, partial: 60.8, critpath: 279.2, mem: 21.5 }
    ]
  },

  // ---- 记忆质量（test_r4，243 对话 / 1290 探针，只读一次）----
  memory: {
    source: "r4/results/r_v1_{B0,C0,RgoldC,Rtxt}_tr4*.json",
    n: { total: 1290, mid: 736, profile: 382, update: 172 },
    conds: [
      { name: "B0 常数槽",        mid: 0.254, profile: 0.775, update: 0.081 },
      { name: "C0 完整前缀",      mid: 0.440, profile: 0.736, update: 0.337 },
      { name: "RgoldC oracle",   mid: 0.519, profile: 0.775, update: 0.314 },
      { name: "Rtxt k5 主推",     mid: 0.454, profile: 0.723, update: 0.302 }
    ],
    midVsC0: { delta: +1.36, ci: [-1.48, +4.14] },
    profileVsC0: { delta: -1.31 },
    profileVsB0: { delta: -5.24, ci: [-9.60, -1.08] },
    recallAtK: { r3k2: 0.258, r4k5: 0.599 },
    ceil: { recall: 1.000, acc: 0.462, inContextWrong: 192, inContextTotal: 357 }
  },

  // ---- 事实类型 × 深度桶召回（由 r4/results/r_v1_*_tr4*.json 的 per_point 现算，[acc, n]）----
  // 注：profile 探针不出现在 d50+ 桶，mid/update 不出现在 d5 桶 —— 为数据集构造所致，非缺测。
  clsDepth: {
    "B0": {
        "profile/d5": [
            0.7819,
            243
        ],
        "profile/d20": [
            0.7284,
            81
        ],
        "profile/d50": [
            0.8103,
            58
        ],
        "mid/d20": [
            0.2549,
            306
        ],
        "mid/d50": [
            0.2452,
            314
        ],
        "mid/d50+": [
            0.2759,
            116
        ],
        "update/d20": [
            0.1081,
            74
        ],
        "update/d50": [
            0.0658,
            76
        ],
        "update/d50+": [
            0.0455,
            22
        ]
    },
    "C0": {
        "profile/d5": [
            0.8025,
            243
        ],
        "profile/d20": [
            0.6296,
            81
        ],
        "profile/d50": [
            0.6034,
            58
        ],
        "mid/d20": [
            0.4477,
            306
        ],
        "mid/d50": [
            0.4459,
            314
        ],
        "mid/d50+": [
            0.4052,
            116
        ],
        "update/d20": [
            0.4189,
            74
        ],
        "update/d50": [
            0.2632,
            76
        ],
        "update/d50+": [
            0.3182,
            22
        ]
    },
    "Rtxt": {
        "profile/d5": [
            0.7819,
            243
        ],
        "profile/d20": [
            0.6049,
            81
        ],
        "profile/d50": [
            0.6379,
            58
        ],
        "mid/d20": [
            0.4967,
            306
        ],
        "mid/d50": [
            0.4268,
            314
        ],
        "mid/d50+": [
            0.4138,
            116
        ],
        "update/d20": [
            0.3784,
            74
        ],
        "update/d50": [
            0.2237,
            76
        ],
        "update/d50+": [
            0.3182,
            22
        ]
    }
}
};
