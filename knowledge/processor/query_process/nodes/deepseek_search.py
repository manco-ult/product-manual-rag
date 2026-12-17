"""与原问题、HyDE 两路本地检索并行的可选网页搜索。"""
import asyncio
import re
from urllib.parse import urlsplit

import httpx

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState


SEARCH_URL = "https://api.deepseek.com/v1/tools/search"


def parse_results(payload: dict, limit: int) -> list[dict[str, str]]:
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("缺少搜索结果列表")
    docs = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = row.get("url")
        if not isinstance(url, str) or len(url) > 2048 or any(c.isspace() for c in url):
            continue
        try:
            parsed = urlsplit(url)
            if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username is not None:
                continue
        except ValueError:
            continue
        if url in seen:
            continue
        text = next((v.strip() for v in (row.get("snippet"), row.get("summary"))
                     if isinstance(v, str) and v.strip()), "")
        if not text:
            continue
        title = row.get("title")
        title = " ".join(title.split()) if isinstance(title, str) else ""
        docs.append({"url": url, "title": title[:160] or parsed.hostname, "snippet": text[:1200]})
        seen.add(url)
        if len(docs) == limit:
            break
    return docs


def matches_product(doc: dict, names: list[str]) -> bool:
    """已知型号时要求标题或摘要提到该型号，防止通用操作说明混入。"""
    text = f"{doc['title']} {doc['snippet']}".lower()
    found_model = False
    for name in names:
        codes = re.findall(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*", name.lower())
        models = [s for s in codes if len(s) >= 3 and any(c.isdigit() for c in s)]
        if not models:
            continue
        found_model = True
        model = max(models, key=len)
        pattern = r"[-_\s]*".join(re.split("[-_]", model))
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", text):
            return True
    return not found_model


class DeepSeekSearchNode(BaseNode):
    name = "deepseek_search_node"

    def process(self, state: QueryGraphState) -> dict:
        query = (state.get("rewritten_query") or "").strip()
        if not self.config.deepseek_search_enabled or not query or not state.get("item_names"):
            return {"web_search_docs": []}

        # 查询图通过 invoke 在工作线程中运行。只写本分支的状态字段。
        try:
            docs = asyncio.run(self._search(query))
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else "-"
            self.logger.warning("联网搜索降级，继续使用手册 task=%s error=%s status=%s",
                                state.get("task_id"), type(exc).__name__, status)
            docs = []
        matched = [doc for doc in docs if matches_product(doc, state["item_names"])]
        self.logger.info("DeepSeek 网页候选 task=%s count=%d matched=%d",
                         state.get("task_id"), len(docs), len(matched))
        return {"web_search_docs": matched}

    async def _search(self, query: str) -> list[dict[str, str]]:
        limit = self.config.deepseek_search_count
        timeout = self.config.deepseek_search_timeout
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
                response = await client.post(
                    SEARCH_URL,
                    headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
                    json={"query": query, "count": limit, "need_content": False},
                )
                response.raise_for_status()
                return parse_results(response.json(), limit)
