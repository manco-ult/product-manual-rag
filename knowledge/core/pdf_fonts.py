"""Configure optional PDFium fallback fonts in the isolated MinerU process."""
import ctypes
import os
from pathlib import Path
import runpy
import sys


def configure_pdf_fonts():
    import pypdfium2 as pdfium
    from pypdfium2 import raw, _library_scope

    font_dir = Path(os.environ["MINERU_FONT_DIR"])
    if not font_dir.is_dir():
        raise RuntimeError("未找到中文字体目录，请设置MINERU_FONT_DIR为包含中文TTF/TTC的目录")
    # 必须在打开任何PDF之前重新初始化；字体路径缓冲区保持到进程退出。
    paths = (ctypes.c_char_p * 2)(os.fsencode(font_dir), None)
    config = raw.FPDF_LIBRARY_CONFIG(
        version=2,
        m_pUserFontPaths=ctypes.cast(paths, ctypes.POINTER(ctypes.POINTER(ctypes.c_char))),
        m_pIsolate=None, m_v8EmbedderSlot=0,
    )
    _library_scope.destroy_lib()
    raw.FPDF_InitLibraryWithConfig(config)
    pdfium.internal.LIBRARY_AVAILABLE.value = True
    print(f"PDFium替代字体目录：{font_dir}", flush=True)
    return paths, config


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("用法：python -I pdf_fonts.py MINERU [参数]")
    font_resources = configure_pdf_fonts()
    script = sys.argv.pop(1)
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
