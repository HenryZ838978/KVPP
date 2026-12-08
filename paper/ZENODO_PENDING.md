# Zenodo 发布 —— 草稿已就绪，**只剩 publish 待 Henry 拍板**

> 2026-12-07 R4 收尾时建草稿 + 预留 DOI，当时 PDF 与元数据因 403 限流未完成。
> **2026-12-08 限流已解除**（本机 DNS 恢复正常解析、API 返回 200），PDF 与元数据已补齐。

## 已完成

- 草稿 deposition：**id `24935784`**，state `unsubmitted`
- **预留 DOI：`10.5281/zenodo.24935784`**（已写进 `PAPER.md` 标题行与 PDF）
- bucket：`https://zenodo.org/api/files/b37e788d-a06d-4e5b-8b61-84497c2b3be5`
- **PDF 已上传**（2026-12-08）：`joi_latency_invariance_v1.pdf`，418282 B，md5 `26e99e37cccab0e9864bd73c10577775`
- **元数据已写入**（2026-12-08，`errors: None`）：
  - title `Turn-Count-Invariant Response Latency for Native Voice Agents: Constant KV Slots with Asynchronous Retrieval`
  - upload_type `publication` / publication_type `preprint`
  - creators `[{"name": "Zhang, Jing"}]`
  - description = `PAPER.md` 摘要全文（HTML）
  - license `cc-by-4.0`，version `1.0`，language `eng`
  - keywords: voice agents / response latency / KV cache / long-context memory / RAG / conversational AI / interaction latency / speech interfaces
  - related_identifiers：`https://github.com/HenryZ838978/SDE`（isSupplementedBy）、`10.5281/zenodo.24672318`（isPartOf）

## 仅剩一步：publish（需 Henry 决定）

```bash
curl -sS -X POST -H "Authorization: Bearer $ZENODO_TOKEN" \
  "https://zenodo.org/api/deposit/depositions/24935784/actions/publish"
```

**不可逆**：DOI 永久生效、文件不可改（只能出新版本）。自动化 run 一律不执行此步。

> 2026-12-08 05:5x 与 12:0x 两次复核：本机到 `zenodo.org:443` **仍连不通**（curl exit 7，DNS/网络层，
> 非 403 限流）。草稿状态未能实查，以 2026-12-07 的 `unsubmitted` 为准。
> publish 前请先确认网络恢复（`curl -I https://zenodo.org` 返回 200）。

## publish 前 Henry 应先看一眼的事（2026-12-08 新增）

R5（摘要压缩单臂，2026-12-08 00:55 验收通过）**定量证伪了 R4 的「干扰 ∝ 插入量」机制归因**：
插入量降 4.8 倍（367→76 token），profile 退化没有缓解、相对 Rtxt 还深 3.4pp。

当前 PDF（v1）与 `DEVLOG.md:333` 写的是 R4 当时的「干扰 ∝ 插入量」解释。
摘要里的主张（时延不变性、recall 1.000 时准确率仍 0.462、缺口在读出）**不受影响**，
但若要在 v1 里避免留下一条已被自家后续实验推翻的机制解释，宜**先改稿再 publish**；
若按「v1 如实反映 R4 时点认知、R5 结论留给下一版」处理，也可直接 publish。
这是口径选择，留给 Henry。
