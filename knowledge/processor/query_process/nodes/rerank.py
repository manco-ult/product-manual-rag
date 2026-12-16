import math
from typing import List, Dict, Any

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients

"""
Rerank重排序节点
使用Reranker模型对RRF融合结果和网络搜索结果进行重排序，
并通过优化版断崖检测实现动态 TopK截断。
"""


class RerankNode(BaseNode):
    """Rerank  重排序节点
        流程：
            合并多源文档 -> Reranker计算相关性 ->  断崖检测动态截断
    """

    name = "rerank_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """执行重排序"""

        # 1.获取query信息
        # 这行代码从 state 字典中获取用户查询语句：优先取 rewritten_query（改写后的查询），
        # 若为空或不存在，则回退取 original_query（原始查询），确保 user_query 始终有值。
        user_query = state.get("rewritten_query", "") or state.get("original_query", "")

        # 2.合并多源文档 【  RRF结果 + Web MCP结果】
        merged_multi_docs: List[Dict[str, Any]] = self._merge_multi_source__docs(state)

        # 3.Rerank精排
        reranked_docs: List[Dict[str, Any]] = self._rerank_merged_docs(user_query, merged_multi_docs)

        # 4.动态Top_k 截取 （断崖检查 + 绝对分数底线过滤）
        cutoff_docs = self._cliff_catoff(reranked_docs=reranked_docs)

        # 5.更新状态返回
        state["reranked_docs"] = cutoff_docs

        return state

    def _merge_multi_source__docs(self, state: QueryGraphState) -> List[Dict[str, Any]]:
        """合并本地 RRF文档 和  Web MCP搜索文档"""
        final_docs = []

        for rrf_doc in (state.get("rrf_chunks") or []):
            if not isinstance(rrf_doc, dict):
                continue
            content = rrf_doc.get("content", "").strip()
            if not content:
                continue

            title = rrf_doc.get("title", "").strip()
            chunk_id = rrf_doc.get("chunk_id")
            format_rrf_doc = self._format_rrf_docs(
                content=content,
                title=title,
                chunk_id=chunk_id, source="local"
            )
            final_docs.append(format_rrf_doc)

        for web_doc in (state.get("web_search_docs") or []):
            if not isinstance(web_doc, dict):
                continue
            content = web_doc.get("content", "").strip() or web_doc.get("snippet", "").strip()
            if not content:
                continue
            title = web_doc.get("title", "").strip()
            url = web_doc.get("url", "").strip()
            format_web_doc = self._format_rrf_docs(
                content=content,
                title=title,
                url=url,
                source="web"
            )
            final_docs.append(format_web_doc)

        self.logger.info(f"收集到准备Rerank精排的文档数量:{len(final_docs)}")

        return final_docs

    def _format_rrf_docs(self, content: str, title: str, chunk_id=None, url: str = "", source: str = "") -> Dict[str, Any]:
        return {
            "content": content,
            "title": title,
            "chunk_id": chunk_id,
            "url": url,
            "source": source
        }

    def _rerank_merged_docs(self, user_query: str, merged_multi_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """使用Reranker模型对文档进行精排 """
        if not merged_multi_docs:
            return []

        rerank_client = AIClients.get_bge_m3_rerank_client()
        if not rerank_client:
            self.logger.error("重排序模型获取失败")
            return []

        # 准备问题和文档的句子
        query_doc_content_pairs = [(user_query, doc.get("content")) for doc in merged_multi_docs]

        try:
            # Reranker模型计算句子得分:   负无穷 - 正无穷
            rerank_scores = rerank_client.compute_score(sentence_pairs=query_doc_content_pairs)

            # isinstance(rerank_scores, float) or isinstance(rerank_scores, int)
            # 单文档防护    只有一个文档，返回的可能是float或int值。而不是 list ;   这里如果是一个文档的话，也封装成List。保证后续逻辑处理的类型一致.
            if isinstance(rerank_scores, (float, int)):
                rerank_scores = [rerank_scores]

            # 归一化处理
            score_docs = [{**doc, "score": self._sigmoid(score)} for doc, score in
                          zip(merged_multi_docs, rerank_scores)]

            sorted_score_docs = sorted(score_docs, key=lambda x: x["score"], reverse=True)

            return sorted_score_docs
        except Exception as e:
            self.logger.error(f"重排序模型计算分数失败:{e}")
            return [{**doc, "score": None} for doc in merged_multi_docs]

    def _cliff_catoff(self, reranked_docs: List[Dict[str, Any]]) -> List[
        Dict[str, Any]]:
        """断崖检测动态截断
        扫描所有相邻文档分数差，找到最大落差位置进行截断，
        同时保证至少返回 lower_bound 个文档。

        参数:
            reranked_docs: 按分数降序排列的文档列表
            rerank_min_top_k: 最少返回文档数
            rerank_max_top_k: 最多返回文档数

        返回值:
            截断后的文档列表
        """
        upper_bound = min(self.config.rerank_max_top_k, len(reranked_docs))
        lower_bound = min(self.config.rerank_min_top_k, upper_bound)

        if upper_bound <= 1:
            return reranked_docs[:upper_bound]

        cut_off = upper_bound
        max_gap = 0.0

        for i in range(0, upper_bound - 1):
            current_score = reranked_docs[i].get("score")
            next_score = reranked_docs[i + 1].get("score")

            if current_score is None or next_score is None:
                continue

            # 分数差值
            gap = current_score - next_score

            if gap >=self.config.rerank_gap_abs and gap > max_gap:  #self.config.rerank_gap_abs=0.15
                max_gap = gap
                cut_off = i + 1
                self.logger.info(f"位置{cut_off}发生断崖，gap={gap:.4f}")
        # 兜底：不管断崖在哪，至少保留lower_bound个
        cut_off = max(cut_off, lower_bound)
        return reranked_docs[:cut_off] #左闭开区间：包含起始位置，不包含结束位置

    @staticmethod #避免实例方法调用时第一个参数传入self
    def _sigmoid(score: float) -> float:
        """sigmoid归一化，将( -∞ , +∞ )   映射到 （0,1）
            exp(x) 就是以自然常数 e=2.71828 为底的指数函数
            exp(10) ≈ 22026  →  1 / (1 + 22026) ≈ 0.0000454  ≈ 0
            exp(-10) ≈ 0.0000454  →  1 / (1 + 0.0000454) ≈ 0.99995  ≈ 1
        """
        return 1.0 / (1.0 + math.exp(-score))
