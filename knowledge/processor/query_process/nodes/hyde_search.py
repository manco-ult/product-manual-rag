from typing import Dict, Any, List

from langchain_core.messages import SystemMessage, HumanMessage

from knowledge.processor.import_process.exceptions import StateFieldError
from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompt.query_prompt import HYDE_USER_PROMPT_TEMPLATE
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query


class HyDeSearchNode(BaseNode):
    """
    HyDE 检索节点
    流程：
        参数校验 -> LLM生成假设文档 -> 拼接原查询 ->  向量化 ->  混合检索
    """

    # 节点名称
    name = "hyde_search_node"

    # Python 3.10 之后可以用 | 替代 Union，写法更简洁：
    #def process(self, state: QueryGraphState) -> Union[QueryGraphState, Dict[str, Any]]:
    def process(self, state: QueryGraphState) -> QueryGraphState | Dict[str, Any]:

        """
        执行HyDE 检索
        :param state: 含  rewritten_query和item_names
        :return: {"hyde_embedding_chunks":[...]} 搜索结果列表
        """

        # 1.参数校验
        validated_query, validate_item_names = self._validate_query_inputs(state)

        # 2.生成假设性文档
        hy_document = self._generate_by_document(validated_query, validate_item_names)

        # 3.获取依赖 + 文档拼接 + 向量化
        bge_m3_client = AIClients.get_bge_m3_client()
        milvus_client = StorageClients.get_milvus_client()
        if not bge_m3_client or not milvus_client:
            return state
        embedding_document = f"{validated_query}\n{hy_document}"

        if not embedding_document:
            self.logger.warning("embedding_document 为空，跳过 HyDE 检索")
            return state

        embedding_result = generate_bge_m3_hybrid_vectors(bge_m3_client, [embedding_document], is_query=True)
        if not embedding_result:
            return state

        # 4.构建过滤条件
        filter_expr = self._item_names_filter_expr(validate_item_names)

        # 5.创建搜索请求 +执行检索
        hybrid_search_requests = create_hybrid_search_requests(dense_vector=embedding_result['dense'][0],
                                                               sparse_vector=embedding_result['sparse'][0],
                                                               expr=filter_expr,
                                                               limit=5)

        resp = execute_hybrid_search_query(milvus_client=milvus_client,
                                           collection_name=self.config.chunks_collection,
                                           search_requests=hybrid_search_requests,
                                           output_fields=["chunk_id", "content", "item_name", "title"])

        if not resp or not resp[0]:
            return state

        # 6.返回结果
        return {"hyde_embedding_chunks": resp[0]}

    def _validate_query_inputs(self, state):
        """参数校验"""
        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(node_name=self.name, field_name="rewritten_query", expected_type=str)
        if not item_names or not isinstance(item_names, list):
            raise StateFieldError(node_name=self.name, field_name="item_names", expected_type=list)

        return rewritten_query, item_names

    def _generate_by_document(self, validated_query: str, validate_item_names: List[str]) -> str:
        """使用LLM生成假设性文档"""
        # 1.获取LLM客户端
        llm_client = AIClients.get_llm_openai(False)

        # 2.判断客户端是否存在
        if not llm_client:
            return ""

        # 3.获取系统提示词和用户提示词
        user_prompt = HYDE_USER_PROMPT_TEMPLATE.format(rewritten_query=validated_query, item_names=validate_item_names)
        system_prompt = f"您是一位{validate_item_names}的技术文档领域的专家，主要擅长编写技术文档，操作手册，文档规格说明。"
        try:
            # 4.获取AIMessage
            llm_response = llm_client.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])

            # 5.获取内容
            llm_content = getattr(llm_response, "content", "")

            # 6.判断是否存在
            if not llm_content:
                return ""

            # 7.返回
            return llm_content
        except Exception as e:
            self.logger.error(f"LLM调用失败：{e}")
            return ""

    def _item_names_filter_expr(self, validate_item_names: List[str]) -> str:
        """构建商品名过滤表达式"""
        quoted = ",".join(f'"{v}"' for v in validate_item_names)
        return f"item_name in [{quoted}]"
