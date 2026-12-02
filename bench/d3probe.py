import base64,json,sys,requests,io,glob,os
from PIL import Image
qs={"long":"The receipt is long, with many line items.",
    "dense":"The receipt is dense or hard to read, with small or faint print.",
    "foreign":"The receipt is written in a language other than English.",
    "simple":"The receipt is short and clean, with only a few clearly printed lines.",
    "hand":"Some of the text is handwritten."}
lab={l["file"]:l for l in json.load(open("data/demo/labels.json"))}
for f in sorted(lab):
    im=Image.open("data/demo/"+f).convert("RGB"); im.thumbnail((1024,1024)); b=io.BytesIO(); im.save(b,"JPEG",quality=90)
    url="data:image/jpeg;base64,"+base64.b64encode(b.getvalue()).decode()
    r=requests.post("http://127.0.0.1:8899/v1/systemone",json={"model":"vllm-sr/d3-flash","state":"A user uploaded this image to a receipt scanning app. Check whether it is a receipt that can be read.","images":[url],"questions":{k:{"type":"noul","instructions":v} for k,v in qs.items()}},timeout=60).json()
    a=r["answers"]; print(f"{f:34} {lab[f]['expected_route']:8}", " ".join(f"{k}={float(a[k]['noul']):.2f}" for k in qs), "ms",r.get("usage"))
