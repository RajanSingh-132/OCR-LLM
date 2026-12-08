import logging
import os
import random
import threading
import time
import boto3
from botocore.config import Config as BotoConfig
from langchain_groq import ChatGroq
from langchain_aws import BedrockEmbeddings
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), ".env"))

_embeddings_cache = None
_llm_cache = {}

# Single chat LLM provider for the whole service: Groq.
# GROQ_MODEL        — text model (JSON extract, /ask answers, intent, domain
#                     detect, query planners, analytics)
# GROQ_VISION_MODEL — image-capable model (vision OCR of scanned pages)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
LLM_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
VISION_LLM_MODEL = os.environ.get(
    "GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"
)

# Reasoning models (gpt-oss) think before answering, and those thinking tokens
# count against max_tokens. A small budget (e.g. 150) gets used up by thinking
# alone and the answer comes back empty. So: keep thinking short, and never
# give the model fewer than MIN_COMPLETION_TOKENS. The prompts themselves
# still decide how long the visible answer is.
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "low").strip().lower()
MIN_COMPLETION_TOKENS = int(os.environ.get("MIN_COMPLETION_TOKENS", "1024"))


def _is_reasoning_model(model_name: str) -> bool:
    return (model_name or "").lower().startswith("openai/gpt-oss")


def completion_tokens(requested: int) -> int:
    """max_tokens to send: the requested size, raised to MIN_COMPLETION_TOKENS."""
    try:
        requested = int(requested)
    except (TypeError, ValueError):
        requested = 0
    return max(MIN_COMPLETION_TOKENS, requested)

BEDROCK_MODEL = os.environ.get("bedrockmodel", "amazon.titan-embed-text-v2:0")
BEDROCK_ACCESS_KEY = os.environ.get("accesskey", "")
BEDROCK_SECRET_KEY = os.environ.get("secretaccesskey", "")
BEDROCK_REGION = os.environ.get("awsregion", "us-east-1")
BEDROCK_MAX_POOL_CONNECTIONS = int(os.environ.get("BEDROCK_MAX_POOL_CONNECTIONS", "130"))

# Max Bedrock embedding calls running at the same time in THIS process, shared
# by every tenant thread of the sync (order/trip/invoice). Companies can sync in
# parallel while the total load on the Bedrock quota stays at this number.
BEDROCK_MAX_CONCURRENT = max(1, int(os.environ.get("BEDROCK_MAX_CONCURRENT", "2")))
bedrock_slot = threading.BoundedSemaphore(BEDROCK_MAX_CONCURRENT)

# When Bedrock answers "ThrottlingException / Too many requests", wait and try
# again: 5s, 10s, 20s, 40s, then 60s each time (the per-minute quota resets),
# up to BEDROCK_THROTTLE_RETRIES times before giving up on that record.
BEDROCK_THROTTLE_RETRIES = max(0, int(os.environ.get("BEDROCK_THROTTLE_RETRIES", "10")))
_THROTTLE_FIRST_WAIT = 5.0
_THROTTLE_MAX_WAIT = 60.0
_embed_logger = logging.getLogger("app.embedding_client")


def _is_throttling_error(exc: Exception) -> bool:
    msg = str(exc)
    return "ThrottlingException" in msg or "Too many requests" in msg or "TooManyRequests" in msg


def embed_with_throttle_retry(embeddings, text: str):
    """embed_query() inside the process-wide bedrock_slot, retrying throttled
    calls with a growing wait. The wait happens OUTSIDE the slot, so a waiting
    record does not block other calls. Any other error is raised as-is."""
    wait = _THROTTLE_FIRST_WAIT
    for attempt in range(1, BEDROCK_THROTTLE_RETRIES + 2):
        try:
            with bedrock_slot:
                return embeddings.embed_query(text)
        except Exception as exc:  # noqa: BLE001
            if not _is_throttling_error(exc) or attempt > BEDROCK_THROTTLE_RETRIES:
                raise
            pause = min(wait, _THROTTLE_MAX_WAIT) * random.uniform(0.8, 1.2)
            _embed_logger.warning("Bedrock throttled; retry %d/%d in %.0fs",
                                  attempt, BEDROCK_THROTTLE_RETRIES, pause)
            time.sleep(pause)
            wait *= 2


def get_embeddings():
    """Return Bedrock embeddings only (no LLM loaded)."""
    global _embeddings_cache
    if _embeddings_cache is None:
        if BEDROCK_ACCESS_KEY:
            os.environ["AWS_ACCESS_KEY_ID"] = BEDROCK_ACCESS_KEY
        if BEDROCK_SECRET_KEY:
            os.environ["AWS_SECRET_ACCESS_KEY"] = BEDROCK_SECRET_KEY

        boto_client = boto3.client(
            "bedrock-runtime",
            region_name=BEDROCK_REGION,
            config=BotoConfig(max_pool_connections=BEDROCK_MAX_POOL_CONNECTIONS),
        )
        _embeddings_cache = BedrockEmbeddings(
            client=boto_client,
            model_id=BEDROCK_MODEL,
            region_name=BEDROCK_REGION,
            model_kwargs={"dimensions": 1024},
        )
        print(
            f"[embeddings] Bedrock ready — model={BEDROCK_MODEL}, "
            f"max_pool_connections={BEDROCK_MAX_POOL_CONNECTIONS}"
        )

    return _embeddings_cache


def _get_chat_llm(model_name: str):
    """Groq chat client, cached per model name."""
    if model_name not in _llm_cache:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set. Add it in .env.")
        extra = {}
        if _is_reasoning_model(model_name) and LLM_REASONING_EFFORT:
            extra["reasoning_effort"] = LLM_REASONING_EFFORT
        _llm_cache[model_name] = ChatGroq(
            model=model_name,
            api_key=GROQ_API_KEY,
            temperature=0.0,
            max_retries=1,
            **extra,
        )
        print(f"[llm] chat model ready — model={model_name} {extra or ''}".rstrip())
    return _llm_cache[model_name]


def get_llm():
    """The service's text LLM — JSON extract, /ask answers, intent, domain
    detect, query planners and analytics all use this client."""
    return _get_chat_llm(LLM_MODEL)


def get_models():
    """Return (embeddings, llm). Embeddings=Bedrock; LLM=get_llm()."""
    return get_embeddings(), get_llm()


def get_vision_model_names():
    """Model names tried, in order, for vision OCR."""
    return [VISION_LLM_MODEL]


def get_vision_llm(model_name: str = None):
    """Vision OCR client (accepts multimodal image messages)."""
    return _get_chat_llm(model_name or VISION_LLM_MODEL)
