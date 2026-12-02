"""Reads a receipt in two steps: OCR on the GPU (ocr/server.py, RapidOCR PP-OCRv6 on PyTorch/ROCm) turns the photo
into text, then gpt-oss (20B or 120B, the model D3's check picked) turns that text into JSON, through the Router.

gpt-oss is text-only, so the OCR step is what lets it read a photo. The JSON schema is enforced with response_format.
"""
import io
import json
import os
import re
import time
import uuid

import requests
from PIL import Image

from check import MODEL_LABEL, ROUTER_URL

ROUTER = f"{ROUTER_URL}/v1/chat/completions"
OCR_URL = os.environ.get("OCR_URL", "http://127.0.0.1:8106").rstrip("/")
REASONING = os.environ.get("REASONING_EFFORT", "low")  # gpt-oss reasoning effort; low keeps the read fast
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["store_name", "date", "currency", "items", "subtotal", "tax", "service_charge", "discount", "total"],
          "properties": {
              "store_name": {"type": ["string", "null"]},
              "date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
              "currency": {"type": ["string", "null"]},
              "items": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["name", "quantity", "amount"],
                  "properties": {"name": {"type": "string"}, "quantity": {"type": "number"},
                                 "unit_price": {"type": ["number", "null"]}, "amount": {"type": "number"}}}},
              "subtotal": {"type": ["number", "null"]}, "tax": {"type": ["number", "null"]},
              "service_charge": {"type": ["number", "null"]}, "discount": {"type": ["number", "null"]},
              "total": {"type": "number"}}}
PROMPT = ("The text below was read from a photo of a shop receipt by OCR, one printed row per line. OCR can misread "
          "characters (1 for i, 0 for O). Read it into JSON. Copy only what is printed: never calculate, guess or "
          "fill in a value. Item names as printed (fix obvious OCR letter swaps). Amounts are plain numbers in the "
          "receipt's currency, keeping cents when printed (for example 'Rp 45.500' is 45500 and '$4.25' is 4.25). "
          "The amount printed on an item's row is that line's amount (already quantity times price); set unit_price "
          "only when a separate price per unit is printed. Discount is a positive number. Leave out zero-priced add-on lines. Subtotal, tax and service charge only if "
          "printed as their own lines. Currency only if a symbol or code is printed (Rp, RM, CHF, $, ...), as printed; "
          "otherwise null. Date only if printed and readable, as YYYY-MM-DD (European receipts write day.month.year); "
          "otherwise null. Store name null if not printed.")
MAX_TOKENS = 4096  # reasoning plus JSON; a 60-item receipt is about 2,500 tokens of JSON
# Small images are upscaled before OCR: the recognizer drops decimal points on small print. Measured 2026-11-18 on the
# demo set: at a 700 px shorter side the 350 px cash template still read "$400" for $4.00 and "$75.50" for $15.50,
# and the 359 px matcha invoice "Sub Total 1200" for 12.00; at 1400 px all three read right, and the CORD photos
# (576 px and up) read the same at any scale. Warm, ~170 ms per image either way.
OCR_MIN_SIDE = 1400


class TooLong(Exception):
    """The model ran out of output tokens (or wrote JSON that does not parse); the message is shown to the user."""


class NoText(Exception):
    """OCR found no text on the image."""


def too_long(model, text, max_tokens):
    n = len(re.findall(r'"name"\s*:', text or ""))
    read = f" after reading about {n} item{'s' if n != 1 else ''}" if n else ""
    return TooLong(f"This receipt is too long for the demo: {MODEL_LABEL.get(model, model)} hit its {max_tokens:,}-token "
                   f"output limit{read}. Receipts up to about 60 items are supported.")


def for_ocr(image_bytes):
    """Upscales images whose shorter side is under OCR_MIN_SIDE (LANCZOS, whole factor); others pass unchanged."""
    im = Image.open(io.BytesIO(image_bytes))
    short = min(im.size)
    if short >= OCR_MIN_SIDE:
        return image_bytes
    f = -(-OCR_MIN_SIDE // short)  # ceil
    im = im.convert("RGB").resize((im.width * f, im.height * f), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "PNG")
    return buf.getvalue()


def ocr(image_bytes, timeout=(3, 60)):
    """Returns the OCR service's answer: {"lines": [...], "text": "...", "ms": GPU time}, plus "wall_ms" (end to end,
    with the upscale and HTTP)."""
    t = time.perf_counter()
    r = requests.post(f"{OCR_URL}/ocr", data=for_ocr(image_bytes), timeout=timeout)
    r.raise_for_status()
    out = r.json()
    out["wall_ms"] = round((time.perf_counter() - t) * 1000, 1)
    return out


def read_text(text, model, timeout=(3, 180), cold=True, max_tokens=MAX_TOKENS):
    """gpt-oss reads OCR text into the receipt JSON. Returns (receipt dict, ms, usage).

    cold: a fresh vLLM cache_salt per request, so a repeated image does not reuse cached prefix blocks: every real
    upload is a new photo, so the cold time is the representative one."""
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": REASONING,
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "receipt", "schema": SCHEMA, "strict": True}}}
    if cold:
        body["cache_salt"] = uuid.uuid4().hex
    t = time.perf_counter()
    r = requests.post(ROUTER, json=body, timeout=timeout)
    r.raise_for_status()
    ms = round((time.perf_counter() - t) * 1000, 1)
    out = r.json()
    choice = out["choices"][0]
    content = choice["message"].get("content") or ""
    if choice.get("finish_reason") == "length":
        raise too_long(model, content, max_tokens)
    try:
        return json.loads(content), ms, out.get("usage", {})
    except json.JSONDecodeError:
        raise too_long(model, content, max_tokens) from None


def extract(image_bytes, model, ocr_result=None, **kw):
    """OCR (unless `ocr_result` is given), then `model` reads the text. Returns (receipt, ocr_result, llm_ms, usage)."""
    o = ocr_result or ocr(image_bytes)
    if not o["text"].strip():
        raise NoText("OCR found no text on this image, so there is nothing to read.")
    rc, ms, usage = read_text(o["text"], model, **kw)
    return rc, o, ms, usage
