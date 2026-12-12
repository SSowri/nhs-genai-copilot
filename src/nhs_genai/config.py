"""Paths and settings, overridable with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("NHS_GENAI_ROOT", Path(__file__).resolve().parents[2]))
POLICY_DIR = ROOT / "data" / "policies"
STRUCTURED_DIR = ROOT / "data" / "structured"
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = ROOT / "results"

# Model settings
PROVIDER = os.getenv("LLM_PROVIDER", "mock")  # mock | bedrock | azure
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0")
BEDROCK_REGION = os.getenv("AWS_REGION", "eu-west-2")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

TOP_K = int(os.getenv("RAG_TOP_K", "4"))
MIN_RETRIEVAL_SCORE = float(os.getenv("RAG_MIN_SCORE", "1.5"))
MIN_MATCHED_TERMS = int(os.getenv("RAG_MIN_MATCHED_TERMS", "2"))
