"""Build the PDF conversion command for a local or separately installed MinerU."""
import os
from pathlib import Path
import shutil


def conversion_command(pdf: Path, output: Path) -> list[str]:
    executable = os.getenv("MINERU_EXECUTABLE") or shutil.which("mineru")
    if not executable or not Path(executable).is_file():
        raise FileNotFoundError("请安装 MinerU 或设置 MINERU_EXECUTABLE")
    cli = Path(executable).resolve()
    cmd = [str(cli)]
    if os.getenv("MINERU_FONT_DIR"):
        # Run PDFium in the tool's own Python environment, not in the web server.
        python = cli.with_name("python")
        if not python.is_file():
            raise FileNotFoundError("使用自定义字体时，请指定 MinerU 虚拟环境内的命令")
        cmd = [str(python), "-I", str(Path(__file__).with_name("pdf_fonts.py")), str(cli)]
    cmd.extend(["-p", str(pdf), "-o", str(output), "--backend", "pipeline", "--device", "cpu"])
    source = os.getenv("MINERU_MODEL_SOURCE")
    if source:
        cmd.extend(["--source", source])
    return cmd
