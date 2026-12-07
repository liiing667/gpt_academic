import subprocess
import os
from typing import Any, Dict, List, Optional

supports_format = ['.csv', '.docx', '.epub', '.ipynb',  '.mbox', '.md', '.pdf',  '.txt', '.ppt', '.pptm', '.pptx', '.bat']

def convert_to_markdown(file_path: str) -> str:
    """
    将支持的文件格式转换为Markdown格式
    Args:
        file_path: 输入文件路径
    Returns:
        str: 转换后的Markdown文件路径，如果转换失败则返回原始文件路径
    """
    _, ext = os.path.splitext(file_path.lower())

    if ext in ['.docx', '.doc', '.pptx', '.ppt', '.pptm', '.xls', '.xlsx', '.csv', 'pdf']:
        try:
            # 创建输出Markdown文件路径
            md_path = os.path.splitext(file_path)[0] + '.md'
            # 使用markitdown工具将文件转换为Markdown
            command = f"markitdown {file_path} > {md_path}"
            subprocess.run(command, shell=True, check=True)
            print(f"已将{ext}文件转换为Markdown: {md_path}")
            return md_path
        except Exception as e:
            print(f"{ext}转Markdown失败: {str(e)}，将继续处理原文件")
            return file_path

    return file_path

def _page_from_reader_document(index: int, doc: Any) -> Dict[str, Any]:
    """Convert one SimpleDirectoryReader Document into a page-segment dict."""
    text = getattr(doc, "text", "") or ""
    metadata = getattr(doc, "metadata", None) or {}
    # llama_index readers expose ``page_label`` for paginated formats (pdf, pptx ...)
    page_label = metadata.get("page_label") if isinstance(metadata, dict) else None
    try:
        page_number = int(page_label) if page_label is not None else index + 1
    except (TypeError, ValueError):
        page_number = index + 1
    return {
        "page_number": page_number,
        "page_label": str(page_label) if page_label is not None else str(index + 1),
        "text": text,
        "char_start": 0,
        "char_end": len(text),
    }


def extract_pages(file_path: str) -> Optional[List[Dict[str, Any]]]:
    """
    Extract a document as a list of page segments instead of one flat string.

    Each segment keeps its own page label / ordinal, so the downstream importer
    can build traceable, individually citable nodes. Empty pages are skipped.
    Returns ``None`` when parsing fails and a marker string when the format is
    unsupported.
    """
    from llama_index.core import SimpleDirectoryReader
    _, ext = os.path.splitext(file_path.lower())

    # 使用 SimpleDirectoryReader 处理它支持的文件格式
    if ext in supports_format:
        try:
            reader = SimpleDirectoryReader(input_files=[file_path])
            print(f"Extracting text from {file_path} using SimpleDirectoryReader")
            documents = reader.load_data()
            print(f"Complete: Extracting text from {file_path} using SimpleDirectoryReader")
            pages = [
                _page_from_reader_document(index, doc)
                for index, doc in enumerate(documents)
            ]
            pages = [page for page in pages if (page.get("text") or "").strip()]
            if not pages:
                return None
            # renumber ordinals after dropping empty pages
            for ordinal, page in enumerate(pages, start=1):
                page["page_number"] = ordinal
            return pages
        except Exception as e:
            print(f"extract_pages failed for {file_path}: {e}")
            return None
    else:
        return '格式不支持'


# Backward-compatible flat extraction; page-aware callers should use extract_pages.
def extract_text(file_path):
    pages = extract_pages(file_path)
    if pages is None:
        return None
    if isinstance(pages, str):
        # unsupported-format marker
        return pages
    return '\n'.join(page["text"] for page in pages)
