"""Probe: OCR text -> gpt-oss JSON on demo receipts, 20b vs 120b, vs labels.json truth. Run on the droplet."""
import json, sys, time, requests, os
sys.path.insert(0, "app")
from extract import SCHEMA
DEMO = "data/demo"
labels = {l["file"]: l for l in json.load(open(f"{DEMO}/labels.json"))}
PROMPT = ("The text below was read from a photo of a shop receipt by OCR, one printed row per line. OCR can misread "
          "characters (1 for i, 0 for O). Read it into JSON. Copy only what is printed: never calculate, guess or fill "
          "in a value. Item names as printed (fix obvious OCR letter swaps). Amounts are plain numbers in the receipt's "
          "currency, keeping cents when printed (for example 'Rp 45.500' is 45500 and '$4.25' is 4.25). Discount is a "
          "positive number. Leave out zero-priced add-on lines. Subtotal, tax and service charge only if printed as "
          "their own lines. Currency only if a symbol or code is printed (Rp, RM, CHF, $, ...), as printed; otherwise "
          "null. Date only if printed and readable, as YYYY-MM-DD (European receipts write day.month.year); otherwise "
          "null. Store name null if not printed.")
ports = {"oss20b": 8102, "oss120b": 8104}
files = sys.argv[1].split(",")
effort = sys.argv[2] if len(sys.argv) > 2 else "low"
for f in files:
    raw = open(f"{DEMO}/{f}", "rb").read()
    o = requests.post("http://127.0.0.1:8106/ocr", data=raw, timeout=60).json()
    print(f"\n### {f}  OCR {o['ms']} ms, {len(o['lines'])} boxes; truth total={labels[f].get('truth',{}).get('total')} items={labels[f].get('truth',{}).get('items')}")
    for m, p in ports.items():
        body = {"model": m, "temperature": 0, "max_tokens": 4096, "reasoning_effort": effort,
                "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": o["text"]}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "receipt", "schema": SCHEMA, "strict": True}}}
        t = time.perf_counter()
        try:
            r = requests.post(f"http://127.0.0.1:{p}/v1/chat/completions", json=body, timeout=180)
            ms = (time.perf_counter() - t) * 1000
            out = r.json(); u = out.get("usage", {})
            rc = json.loads(out["choices"][0]["message"]["content"])
            print(f"  {m:8} {ms:6.0f} ms  p={u.get('prompt_tokens')} c={u.get('completion_tokens')}  total={rc['total']} {rc['currency']} date={rc['date']} store={rc['store_name']!s:.30} items={[i['amount'] for i in rc['items']]}")
        except Exception as e:
            print(f"  {m} FAIL {e} {str(r.text)[:300] if 'r' in dir() else ''}")
