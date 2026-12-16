import asyncio
import json
from json import JSONDecodeError
from typing import List, Tuple, Union, Dict, Any

from agents.mcp import MCPServerStreamableHttp

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState


class WebSearchMcpNode(BaseNode):
    """MCP网络搜索节点"""

    # 节点名称
    name = "web_search_mcp_node"

    def process(self, state: QueryGraphState) -> Union[QueryGraphState, dict]:
        """执行网络搜索"""
        # 百炼联网工具单独鉴权，绝不转发模型供应商的密钥。
        if not self.config.mcp_dashscope_api_key or not self.config.mcp_dashscope_base_url:
            return {"web_search_docs": []}

        # 1.参数校验
        validated_rewritten_query, validate_item_names = self._validate_query_inputs(state)

        # 2.执行MCP检索
        mcp_result = asyncio.run(self._create_execute_web_search(validated_rewritten_query))

        if not mcp_result:
            return {"web_search_docs": []}

        # 3.返回状态
        return {"web_search_docs": mcp_result}

    def _validate_query_inputs(self, state: QueryGraphState) -> Tuple[str, List[str]]:
        """参数校验"""
        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(node_name=self.name, field_name="rewritten_query", expected_type=str)
        if not item_names or not isinstance(item_names, list):
            raise StateFieldError(node_name=self.name, field_name="item_names", expected_type=list)

        return rewritten_query, item_names

    async def _create_execute_web_search(self, validated_rewritten_query: str) -> List[Dict[str, Any]]:
        """
        异步执行MCP网络检索
        :param validated_rewritten_query:
        :return:  搜索列表   每项包含：  title   url   snippet
        """
        # 1.创建MCP 客户端(Streamable HTTP)模式, 自动管理连接
        async with MCPServerStreamableHttp(
                name="search_mcp",
                params={
                    "url": self.config.mcp_dashscope_base_url,
                    "headers": {"Authorization": f"Bearer {self.config.mcp_dashscope_api_key}"},
                    "timeout": 300,
                    "terminate_on_close": True
                },
                max_retry_attempts=2,
                cache_tools_list=True
        ) as client:
            # 2.调用工具获取结果
            execute_tool_result = await client.call_tool(tool_name="bailian_web_search",
                                                         arguments={"query": validated_rewritten_query, "count": 3})

            # 3.解析结果

            # 3.1 获取最外层的对象
            if not execute_tool_result:
                return []

            # 3.2 获取对象的content属性
            if not execute_tool_result.content[0]:
                return []

            # 3.3 获取TextContent对象的text
            content_text = execute_tool_result.content[0].text
            if not content_text:
                return []
            try:
                # 3.4 反序列化
                content_text_json = json.loads((content_text))
                # 1) 获取pages
                pages = content_text_json.get("pages")
                if not pages:
                    return []

                # 2) 遍历每一个结果
                search_result = []
                for page in pages:
                    title = page.get("title", "").strip()
                    snippet = page.get("snippet", "").strip()
                    url = page.get("url", "").strip()
                    search_result.append({"title": title, "url": url, "snippet": snippet})

                # 4.返回结果
                return search_result
            except JSONDecodeError as e:
                self.logger.error(f"反序列化MCP结果失败：{str(e.msg)} - 原文 {e.doc} - 位置 {e.pos}")
                return []
