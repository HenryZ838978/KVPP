# Zenodo 发布 —— 未完成，待续

> 2026-12-07 R4 收尾时执行。**DOI 已预留成功，PDF 上传与元数据未完成**（Zenodo 对 10.158.0.7 整域返回 403 限流）。

## 已完成

- 草稿 deposition 建成：**id `24935784`**
- **预留 DOI：`10.5281/zenodo.24935784`**（已写进 `PAPER.md` 标题行与 PDF）
- bucket：`https://zenodo.org/api/files/b37e788d-a06d-4e5b-8b61-84497c2b3be5`
- PDF 已就位：本机 `paper/joi_latency_invariance_v1.pdf`，服务器 `/tmp/joi_latency_invariance_v1.pdf`
- 服务器上 `/tmp/joi_dep.json` 存了 `{id, bucket, doi}`

## 卡在哪

`zenodo.org` 对服务器 10.158.0.7 返回：

```
403 Forbidden — Access to this resource has been restricted due to unusual traffic from your network.
```

API 的 GET 与 bucket 的 PUT 都被拦（整域，不只是上传）。本机因 DNS 把 zenodo.org 解析成 0.0.0.0 本来就连不上（见 `zenodo-ops` skill）。
相隔 50s 重试仍 403 —— 这是网络层限流，不是一次性抖动。

## 续做步骤（限流解除后，在服务器上跑）

```bash
ssh zhangjing
# 1) 先确认限流已解除
curl -sS -o /dev/null -w '%{http_code}\n' "https://zenodo.org/api/deposit/depositions/24935784?access_token=$ZENODO_TOKEN"
#    返回 200 才往下做；仍 403 就再等

# 2) 上传 PDF
BUCKET=https://zenodo.org/api/files/b37e788d-a06d-4e5b-8b61-84497c2b3be5
curl -sS -X PUT -H 'Content-Type: application/octet-stream' \
  --upload-file /tmp/joi_latency_invariance_v1.pdf \
  "$BUCKET/joi_latency_invariance_v1.pdf?access_token=$ZENODO_TOKEN"

# 3) 填元数据（见下）后 PUT /deposit/depositions/24935784
# 4) 发布：POST /deposit/depositions/24935784/actions/publish
```

元数据（标题 / 摘要 / 关键词 / 许可）已拟好，见本次会话或按 `PAPER.md` 摘要重拟：

- title: `Turn-Count-Invariant Response Latency for Native Voice Agents: Constant KV Slots with Asynchronous Retrieval`
- upload_type `publication` / publication_type `preprint`
- creators `[{"name": "Zhang, Jing"}]`
- license `cc-by-4.0`，version `1.0`，language `eng`
- keywords: voice agents / response latency / KV cache / long-context memory / RAG / conversational AI / interaction latency / speech interfaces
- related_identifiers：`https://github.com/HenryZ838978/SDE`（isSupplementedBy）、`10.5281/zenodo.24672318`（isPartOf，RepRAG）

## 需 Henry 决定

**第 4 步 publish 不可逆**（DOI 永久、文件不可改，只能出新版本）。本次收尾**没有执行 publish**——
要不要公开、以什么版本号公开，留给 Henry 拍板。
