# Copyright (c) Opendatalab. All rights reserved.
"""显式选择的外部 OCR 服务接入边界。"""

from .service import aio_analyze_pdf_with_ocr, analyze_pdf_with_ocr

__all__ = ["aio_analyze_pdf_with_ocr", "analyze_pdf_with_ocr"]
