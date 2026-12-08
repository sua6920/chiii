"""
모델 API 서버 (FastAPI). 사이트의 /api/classify 가 이 서버를 호출한다.

  uvicorn server:app --host 0.0.0.0 --port 8000

POST /predict   {"image_url": "..."} 또는 {"image_base64": "..."}, 선택 {"top_k": 5}
  -> {"model_version": "...", "candidates": [{"jan": "...", "score": 0.91, "name_ko": "...", "character": "..."}]}
POST /similarity {"image_url"/"image_base64", "jan": "4571609380290"}
  -> {"jan": "...", "similarity": 0.83, "same_product_prob": 0.97, "top1": "..."}
     (번개장터 매물 사진이 그 상품과 같은지 판단할 때 사용)
POST /risk {"jan": "...(선택)", "title": "...", "price": 15000, "image_urls": ["...", ...]}
  -> {"score": 0~100, "level": "정상|주의|위험", "probs": {...}, "reasons": [...], "match": {...}}
     (risk_model.joblib 이 없으면 규칙 점수로 대신 계산하고 "source": "rule")
GET  /health
"""
import base64, math, os, urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from common import GoodsNet, open_rgb, eval_tensor
from risk_common import FEATURES, LEVELS, dhash, white_border_ratio, listing_features, to_row, rule_level, explain

MODEL_PATH = os.environ.get('MODEL_PATH', 'model.pt')
API_KEY = os.environ.get('MODEL_API_KEY')          # 설정하면 Authorization: Bearer <키> 필요
TEMP = float(os.environ.get('SCORE_TEMP', '0.05'))  # 코사인 -> 확률 변환 온도

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ck = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
jans, classes = ck['jans'], ck['classes']
net = GoodsNet(len(jans), pretrained=False, backbone=ck['backbone'])
net.load_state_dict(ck['state_dict'])
net.eval().to(dev)
W = F.normalize(net.weight.detach().float(), dim=-1)
jidx = {j: i for i, j in enumerate(jans)}
app = FastAPI(title='chiikawa goods recognizer')

RISK_PATH = os.environ.get('RISK_MODEL_PATH', 'risk_model.joblib')
risk = None
if os.path.exists(RISK_PATH):
    import joblib
    risk = joblib.load(RISK_PATH)
    if risk.get('goods_model_version') != ck['version']:
        print(f"[warn] 위험도 모델은 {risk.get('goods_model_version')} 기준으로 학습됐는데 지금 굿즈 모델은 {ck['version']} 이에요. risk_features.py 부터 다시 돌리는 걸 권장해요.")
RISK_CTX = dict(W=W.cpu().numpy(), jans=jans, classes=classes, jidx=jidx, temp=TEMP,
                official_hashes=risk['official_hashes'] if risk else None,
                official_price=risk['official_price'] if risk else {}, price_stats=risk['price_stats'] if risk else {})


class Req(BaseModel):
    image_url: str | None = None
    image_base64: str | None = None
    top_k: int = 5
    jan: str | None = None


def check_key(auth):
    if API_KEY and auth != f'Bearer {API_KEY}':
        raise HTTPException(401, 'invalid api key')


def load_image(r: Req):
    try:
        if r.image_base64:
            b = base64.b64decode(r.image_base64.split(',')[-1])
        elif r.image_url:
            req = urllib.request.Request(r.image_url, headers={'User-Agent': 'Mozilla/5.0'})
            b = urllib.request.urlopen(req, timeout=15).read()
        else:
            raise HTTPException(400, 'image_url or image_base64 required')
        return open_rgb(b)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f'cannot read image: {e}')


@torch.no_grad()
def embed(im):
    x = eval_tensor(im)[None].to(dev)
    e = net.embed(x) + net.embed(torch.flip(x, dims=[3]))
    return F.normalize(e, dim=-1)[0]


@app.get('/health')
def health():
    return {'ok': True, 'model_version': ck['version'], 'classes': len(jans), 'device': dev,
            'risk_model': risk['version'] if risk else None}


@app.post('/predict')
def predict(r: Req, authorization: str | None = Header(None)):
    check_key(authorization)
    e = embed(load_image(r))
    cos = e @ W.T
    prob = torch.softmax(cos / TEMP, dim=0)
    top = prob.topk(min(max(r.top_k, 1), 10))
    cands = []
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        j = jans[i]
        cands.append(dict(jan=j, score=round(p, 4), cosine=round(float(cos[i]), 4),
                          name_ko=classes.get(j, {}).get('name_ko'), character=classes.get(j, {}).get('character')))
    return {'model_version': ck['version'], 'candidates': cands}


@app.post('/similarity')
def similarity(r: Req, authorization: str | None = Header(None)):
    check_key(authorization)
    if not r.jan or r.jan not in jidx:
        raise HTTPException(400, 'unknown jan')
    e = embed(load_image(r))
    cos = e @ W.T
    prob = torch.softmax(cos / TEMP, dim=0)
    i = jidx[r.jan]
    return {'jan': r.jan, 'similarity': round(float(cos[i]), 4), 'same_product_prob': round(float(prob[i]), 4),
            'top1': jans[int(cos.argmax())], 'model_version': ck['version']}


class RiskReq(BaseModel):
    title: str = ''
    price: float | None = None
    image_urls: list[str] = []
    jan: str | None = None


def fetch_bytes(url):
    h = {'User-Agent': 'Mozilla/5.0'}
    if 'bunjang' in url:
        h['Referer'] = 'https://m.bunjang.co.kr/'
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=10).read()


@app.post('/risk')
def risk_check(r: RiskReq, authorization: str | None = Header(None)):
    check_key(authorization)
    embs, hashes, whites = [], [], []
    for u in r.image_urls[:5]:
        try:
            im = open_rgb(fetch_bytes(u))
        except Exception:
            continue
        embs.append(embed(im).cpu().numpy()); hashes.append(dhash(im)); whites.append(white_border_ratio(im))
    if not embs:
        raise HTTPException(400, 'no readable images')
    f, info = listing_features(np.stack(embs), hashes, whites, r.price, r.title, r.jan, RISK_CTX)
    x = to_row(f)[None]
    if risk:
        m = risk['model']
        p = m.predict_proba(x)[0]
        level = int(p.argmax())
        nf = len(FEATURES)
        contrib = m.predict(x, pred_contrib=True)[0].reshape(len(LEVELS), nf + 1)
        c = contrib[max(level, 1), :nf]          # 정상이어도 '주의' 쪽으로 미는 요인을 이유로 보여준다
        source, version = 'model', risk['version']
    else:
        level = rule_level(f)
        p = np.eye(3)[level]
        c = np.array([1.0 if not (isinstance(f[k], float) and math.isnan(f[k])) else 0.0 for k in FEATURES])
        source, version = 'rule', 'rule-v1'
    score = int(round(100 * (0.5 * p[1] + p[2])))
    reasons = explain(f, info, c) if level > 0 or score >= 25 else []
    clean = {k: (None if isinstance(v, float) and math.isnan(v) else round(float(v), 4)) for k, v in f.items()}
    return {'score': score, 'level': LEVELS[level], 'probs': dict(zip(LEVELS, [round(float(v), 4) for v in p])),
            'reasons': reasons, 'source': source, 'risk_model_version': version,
            'match': {'jan': info['jan'], 'name_ko': classes.get(info['jan'], {}).get('name_ko'),
                      'similarity': clean['match_cos'], 'official_price': info['official_price']},
            'features': clean}
