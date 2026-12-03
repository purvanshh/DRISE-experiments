"""Ingestion layer."""

__all__ = ["process_document"]


def __getattr__(name: str):
    # Lazy re-export: importing ingestion.pipeline eagerly creates a circular
    # import with ocr.ocr_engine (which needs ingestion.exceptions).
    if name == "process_document":
        from ingestion.pipeline import process_document

        return process_document
    raise AttributeError(name)
