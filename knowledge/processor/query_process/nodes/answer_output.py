from typing import List, Dict, Any, Tuple

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompt.query_prompt import ANSWER_PROMPT
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.utils.task_util import set_task_result


class AnswerOutputNode(BaseNode):
    """答案输出节点
        流程：
            检查已有答案 -> 构建提示词 -> LLM生成答案  -> 写入历史 ->  输出答案
    """

    # 节点名称
    name = "answer_output_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        执行答案生成
        :param state: 查询状态：包含  session_id、task_id、reranked_docs
        :return: 更新后的state，包含： answer 和 prompt
        """

        task_id = state.get("task_id")
        is_stream = state.get("is_stream")

        # 1.已有答案直接返回
        if state.get("answer"):
            self._push_existing_answer(state)
        else:
            # 2.没有答案，构建提示词，调用LLM生成答案
            prompt, web_sources = self._build_prompt(state)
            state['prompt'] = prompt
            self._generate_answer(state, prompt, web_sources)

        # 3.写入历史记录
        self._write_history(state)

        # 4.流式模式发送结束事件
        if is_stream:
            push_sse_event(task_id, SSEEvent.FINAL, {"answer": state.get("answer", "")})

        # 5.返回结果
        return state

    # ================================================================== #
    #                    已有答案推送                                       #
    # ================================================================== #
    def _push_existing_answer(self, state: QueryGraphState):
        """非流式模式：存入任务结果；"""
        set_task_result(state['task_id'], "answer", state['answer'])

    # ================================================================== #
    #                    历史记录                                           #
    # ================================================================== #
    def _write_history(self, state: QueryGraphState):
        """将用户问题和助手回答写入 MongoDB 历史记录"""
        session_id = state.get("session_id")
        rewritten_query = state.get("rewritten_query", "") or state.get("original_query", "")
        item_names = state.get("item_names") or []
        try:
            # 1.写用户问题
            save_chat_message(session_id=session_id,
                              role="user",
                              text=state["original_query"],
                              rewritten_query=rewritten_query,
                              item_names=item_names)

            # 2.写助手回复
            if state.get("answer"):
                save_chat_message(
                    session_id=session_id,
                    role="assistant",
                    text=state["answer"],
                    rewritten_query=rewritten_query,
                    item_names=item_names
                )
        except Exception as e:
            self.logger.warning(f"保存历史记录出错：{e}")

    # ================================================================== #
    #                    LLM 生成                                          #
    # ================================================================== #
    def _generate_answer(self, state: QueryGraphState, prompt: str, web_sources: dict):
        """调用LLM生成答案(流式、非流式)"""
        self.log_step("generating answer", "生成答案")
        llm_client = AIClients.get_llm_openai(False)
        if llm_client is None:
            raise ValueError("LLM客户端初始化失败")
        task_id = state.get("task_id")

        if state.get("is_stream"):
            # TODO: 流式生成成功后，按 task_id 保存完整答案，供状态接口取回。
            state["answer"] = self._stream_generate(llm_client, prompt, task_id)
        else:
            state["answer"] = self._invoke_generate(llm_client, prompt)

        # 引用链接由服务端按本轮实际送入模型的文档编号补齐。
        references = [f"{label} {title}\n{url}" for label, (title, url) in web_sources.items()
                      if label in state["answer"]]
        if references:
            suffix = "\n\n【网页来源】\n" + "\n".join(references)
            state["answer"] += suffix
            if state.get("is_stream"):
                push_sse_event(task_id, SSEEvent.DELTA, {"delta": suffix})
        if not state.get("is_stream"):
            set_task_result(task_id, "answer", state["answer"])

    def _stream_generate(self, llm_client, prompt, task_id):
        """ 流式输出"""
        accumulate_answer = ""
        try:
            for chunk in llm_client.stream(prompt):
                delta_text = getattr(chunk, "content", "") or ""
                if delta_text:
                    accumulate_answer += delta_text
                    push_sse_event(task_id, SSEEvent.DELTA, {"delta": delta_text})
        except Exception as e:
            # TODO: 将生成异常传给任务层并记录失败原因，避免把部分回答标记为已完成。
            self.logger.error(f"流式生成答案出错!")
        return accumulate_answer

    def _invoke_generate(self, llm_client, prompt):
        """ 非流式输出"""
        self.log_step("_invoke_generate", "生成答案")
        try:
            response = llm_client.invoke(prompt)
            return response.content
        except Exception as e:
            self.logger.error(f"生成回答出错:{e}")
            return "抱歉,生成回答时出错!"

    # ================================================================== #
    #                    提示词构建                                         #
    # ================================================================== #
    def _build_prompt(self, state: QueryGraphState):
        """根据搜索结果，历史对话组装调用LLM 提示词"""

        # 获取最大字符数预算
        char_budget = self.config.max_context_chars

        # 1.获取问题和商品名称
        question = state.get("rewritten_query") or state.get("original_query", "")
        item_names = state.get("item_names", [])

        # 2.格式化上下文文档
        context_str, char_budget, web_sources = self._format_reranked_docs(state.get("reranked_docs"), char_budget)

        # 3.格式化历史对话
        history_str, char_budget = self._format_chat_history(state.get("history", []), char_budget)

        # 4.组装提示词
        return ANSWER_PROMPT.format(
            context=context_str or "无参考内容",
            history=history_str or "无历史记录",
            item_names=",".join(item_names),
            question=question
        ), web_sources

    def _format_reranked_docs(self, reranked_docs: List[Dict[str, Any]], char_budget: int) -> tuple[str, int, dict]:
        """格式化重排序文档，带字符预算控制"""

        used_chars = 0
        formatted_lines = []

        web_sources = {}
        for idx, doc in enumerate(reranked_docs, 1):
            content = doc.get("content", "").strip()
            if not content:
                continue
            is_web = doc.get("source") == "web"
            label = f"[网页{idx}]" if is_web else f"[{idx}]"
            meta_tags = [label]
            for field in ("source", "chunk_id", "title"):
                value = doc.get(field)
                if value is not None and str(value).strip():
                    meta_tags.append(f"[{field}={str(value).strip()}]")
            relevance_score = doc.get("score")
            if relevance_score is not None:
                meta_tags.append(f"[score={relevance_score:.4f}]")
            doc_entry = " ".join(meta_tags) + "\n" + content
            if used_chars + len(doc_entry) > char_budget:
                break
            if is_web and doc.get("url"):
                web_sources[label] = (doc.get("title") or "网页", doc["url"])
            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2
        return "\n\n".join(formatted_lines), char_budget - used_chars, web_sources

    def _format_chat_history(self, chat_history: List[Dict], char_budget) -> Tuple[str, int]:
        """格式化历史对话，带字符预算控制"""
        formatted_lines = []
        used_chars = 0

        role_label_map = {"user": "用户", "assistant": "助手"}

        for message in chat_history:
            role = message.get("role", "")
            text = message.get("text", "")
            if not text or role not in role_label_map:
                continue
            formatted_line = f"{role_label_map[role]}:{text}"
            if used_chars + len(formatted_line) > char_budget:
                break
            formatted_lines.append(formatted_line)
            used_chars += len(formatted_line) + 1

        return "\n".join(formatted_lines), char_budget - used_chars
