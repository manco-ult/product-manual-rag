"""Offline checks for DeepSeek Search. No model, network or storage calls."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from knowledge.processor.query_process.config import QueryConfig
from knowledge.processor.query_process.nodes.deepseek_search import (
    DeepSeekSearchNode, SEARCH_URL, matches_product, parse_results,
)


def config(**overrides):
    params = dict(openai_api_base="https://api.deepseek.com", openai_api_key="placeholder",
                  default_model="demo", item_model="demo", deepseek_search_enabled=True,
                  deepseek_search_count=3, deepseek_search_timeout=5)
    return QueryConfig(**{**params, **overrides})


class SearchTests(unittest.TestCase):
    state = {"item_names": ["华为显示器 B3-211H"], "rewritten_query": "B3-211H 尺寸",
             "history": ["private"], "original_query": "多大？"}

    def test_config_guards(self):
        for invalid in ({"openai_api_base": "https://api.deepseek.com.example.org"},
                        {"deepseek_search_count": 51}, {"deepseek_search_timeout": 0}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config(**invalid)
        self.assertNotIn("placeholder", repr(config()))

    def test_disabled_or_unconfirmed_skips_search(self):
        with patch.object(DeepSeekSearchNode, "_search") as search:
            for enabled, state in [(False, self.state), (True, {}), (True, {"rewritten_query": "你好"})]:
                node = DeepSeekSearchNode(config(deepseek_search_enabled=enabled))
                self.assertEqual(node.process(state), {"web_search_docs": []})
            search.assert_not_called()

    def test_response_mapping(self):
        url = "https://example.org/product"
        doc = dict(url=url, summary="21.5 英寸", snippet=" ", title="屏幕")
        rows = [None, {}, dict(doc, url="javascript:alert(1)"), dict(doc, url="https://["),
                dict(doc, url="https://x@y"), dict(doc, summary=None), doc, doc,
                dict(doc, url=url+"/2", snippet="a"*2000), dict(doc, url=url+"/3")]
        result = parse_results({"results": rows}, 2)
        self.assertEqual(result[0], dict(title="屏幕", url=url, snippet="21.5 英寸"))
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[1]["snippet"]), 1200)
        self.assertEqual(parse_results({"results": []}, 3), [])

    def test_match_model(self):
        for model, ok in [("B3-211H", True), ("b3211h", True), ("B3-211H2", False),
                          ("B3-211", False), ("其他品牌", False)]:
            self.assertEqual(matches_product(dict(title=model, snippet="显示器"), self.state["item_names"]), ok)
        self.assertTrue(matches_product(dict(title="华为", snippet="B730 用户指南"), ["华为擎云B730"]))

        unrelated = dict(title="键盘", snippet="B3-210")
        self.assertFalse(matches_product(unrelated, ["显示器", "B3-211H"]))
        self.assertTrue(matches_product(unrelated, ["键盘"]))

    def test_only_send_rewritten_query_and_filter_other_models(self):
        doc = dict(title="华为 B3-211H", snippet="21.5 英寸", url="https://example.org/1")
        wrong = dict(doc, title="B3-211H2", url="https://example.org/2")
        res = httpx.Response(200, request=httpx.Request("POST", SEARCH_URL), json={"results": [wrong, doc]})
        with patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=res) as post:
            self.assertEqual(DeepSeekSearchNode(config()).process(self.state), {"web_search_docs": [doc]})
            post.assert_awaited_once_with(SEARCH_URL, headers={"Authorization": "Bearer placeholder"},
                                          json={"query": "B3-211H 尺寸", "count": 3, "need_content": False})

    def test_timeout_and_upstream_failures_are_local_only(self):
        async def slow(*args, **kwargs):
            await asyncio.sleep(2)

        node = DeepSeekSearchNode(config(deepseek_search_timeout=0.05))
        with patch.object(httpx.AsyncClient, "post", side_effect=slow):
            self.assertEqual(node.process(self.state), {"web_search_docs": []})
        request = httpx.Request("POST", SEARCH_URL)
        for res in [httpx.Response(401, request=request), httpx.Response(429, request=request),
                    httpx.Response(200, request=request, json={}), httpx.Response(200, request=request, text="invalid")]:
            with patch.object(httpx.AsyncClient, "post", return_value=res):
                self.assertEqual(node.process(self.state), {"web_search_docs": []})
