"""Offline tests. No model weights, credentials, or database connections required."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from knowledge.core.mineru import conversion_command
from knowledge.core.paths import PROJECT_DIR, get_front_page_dir, get_local_base_dir
from knowledge.prompt.query_prompt import ITEM_NAME_EXTRACT_TEMPLATE, ANSWER_PROMPT


class PortableConfiguration(unittest.TestCase):
    def test_paths_from_another_directory(self):
        with tempfile.TemporaryDirectory() as other:
            subprocess.run(
                [sys.executable, "-c",
                 "from knowledge.core.paths import PROJECT_DIR; import os; "
                 "assert os.environ['BGE_M3_PATH'] == str(PROJECT_DIR / 'models/demo')"],
                cwd=other, check=True,
                env={**os.environ, "PYTHONPATH": str(PROJECT_DIR), "BGE_M3_PATH": "models/demo"},
            )
        self.assertEqual(Path(get_local_base_dir()), PROJECT_DIR / "knowledge/temp_data")

    def test_pages_use_same_origin(self):
        for page in ["chat.html", "import.html"]:
            html = (Path(get_front_page_dir()) / page).read_text(encoding="utf-8")
            self.assertIn("window.location.origin", html)
            self.assertNotIn("127.0.0.1:", html)

    def test_pdf_cli_keeps_spaces_in_paths(self):
        with patch.dict(os.environ, MINERU_EXECUTABLE=sys.executable, MINERU_FONT_DIR="",
                        MINERU_MODEL_SOURCE="local"):
            cmd = conversion_command(Path("设备 A.pdf"), Path("output folder"))
            self.assertEqual(cmd[1:5], ["-p", "设备 A.pdf", "-o", "output folder"])
            self.assertEqual(cmd[-2:], ["--source", "local"])

    def test_prompt_variables(self):
        prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(history_text="历史", query="型号是什么")
        self.assertIn("型号是什么", prompt)
        self.assertIn("证据", ANSWER_PROMPT.format(context="证据", history="", item_names=[], question="问题"))
