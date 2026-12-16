from typing import Tuple, List

from pymilvus import AnnSearchRequest

from knowledge.processor.import_process.exceptions import StateFieldError
from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import item_names_filter, create_hybrid_search_requests, execute_hybrid_search_query


class VectorSearchNode(BaseNode):
    """向量搜索节点"""

    # 节点名称
    name = "vector_search_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """节点处理流程"""

        # 1.参数校验
        validated_query, validate_item_names = self._validate_state(state)

        # 2.获取嵌入模型
        try:
            bge_m3_client = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            self.logger.error(f"BGE-M3嵌入模型获取失败: {e}")
            return state

        # 3.获取Milvus客户端
        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            self.logger.error(f"Milvus客户端获取失败: {e}")
            return state

        # 4.生成混合向量   稠密向量 + 稀疏向量
        try:
            embed_query = generate_bge_m3_hybrid_vectors(bge_m3_client, [validated_query],is_query=True)
        except Exception as e:
            self.logger.error(f"问题[{validated_query}],向量生成失败: {e}")
            return state

        # 5.构建过滤条件
        expr, expr_params = item_names_filter(validate_item_names)

        # 6.创建搜索请求
        hybrid_search_request: List[AnnSearchRequest] = create_hybrid_search_requests(
            dense_vector=embed_query['dense'][0],
            sparse_vector=embed_query['sparse'][0],
            expr=expr,
            expr_params=expr_params,
            limit=5)

        # 7.执行混合检索
        hybrid_search_resp = execute_hybrid_search_query(milvus_client=milvus_client,
                                                         collection_name=self.config.chunks_collection,
                                                         search_requests=hybrid_search_request,
                                                         output_fields=["chunk_id", "content", "item_name", "title"])

        if not hybrid_search_resp or not hybrid_search_resp[0]:
            self.logger.error(f"问题[{validated_query}],混合检索数据不存在")
            return state

        state['embedding_chunks'] = hybrid_search_resp[0]
        self.logger.info(f"问题[{validated_query}],混合检索数据成功：{hybrid_search_resp[0]}")
        # 8.返回结果
        return state

    def _validate_state(self, state: QueryGraphState) -> Tuple[str, List[str]]:
        """校验输入参数"""
        # 1.获取参数
        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        # 2.校验
        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(node_name=self.name, field_name="rewritten_query", expected_type=str)

        if not item_names or not isinstance(item_names, list):
            raise StateFieldError(node_name=self.name, field_name="item_names", expected_type=list)

        # 3.返回
        return rewritten_query, item_names
