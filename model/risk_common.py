"""
번개장터 매물 위험도 모델 공통 모듈

risk_features.py (학습 데이터 만들기), train_risk.py (학습), server.py (/risk API) 가
같은 특징 계산 코드를 쓰도록 여기에 모아 둔다.

위험도는 '가품 판정'이 아니다. 사람이 거래 전에 한 번 더 확인해 볼 만한 신호가 있는지를
0~100 점수와 이유로 보여준다. 라벨도 정상(0) / 주의(1) / 위험(2) 세 단계다.
"""
import math, re
import numpy as np
from PIL import Image

LEVELS = ['정상', '주의', '위험']

# 모델에 들어가는 특징 순서 (바꾸면 다시 학습해야 한다)
FEATURES = [
    'match_cos',          # 매물 사진과 상품 대표 벡터의 코사인 유사도 (사진 중 최댓값)
    'match_prob',         # 그 상품일 확률 (softmax)
    'n_pred_jans',        # 사진마다 1등 상품이 몇 종류로 갈리는지
    'photo_consistency',  # 매물 사진끼리 평균 유사도 (같은 물건을 찍었는지)
    'n_photos',           # 받은 사진 장수 (최대 5)
    'reuse_min_dist',     # 공식 사진과의 최소 해시 거리 (작을수록 공식 사진을 퍼온 것)
    'reuse_count',        # 공식 사진을 퍼온 것으로 보이는 사진 수
    'white_bg_max',       # 흰 배경 비율 최댓값 (공식컷, 쇼핑몰 캡처 느낌)
    'price_log_ratio',    # log(매물가 / 공식 판매가)
    'price_z',            # 같은 상품 매물들 사이에서 가격 z-score
    'title_len',
    'kw_cheap', 'kw_new', 'kw_claim', 'kw_fake', 'kw_china', 'kw_bulk', 'kw_unsure',
    'char_mismatch',      # 제목의 캐릭터와 모델이 예측한 캐릭터가 다름
    'multi_char',         # 제목에 캐릭터가 여러 명 (묶음 판매)
]

KW = {
    'kw_cheap': r'급처|급매|떨이|덤핑',
    'kw_new': r'새상품|새제품|미개봉|미사용|택포함|택\s*있',
    'kw_claim': r'정품(?!\s*(여부|아님|인지))|(?<!비)공식|공홈|정식\s*발매|정발',
    'kw_fake': r'가품|짝퉁|레플|st\b|스타일|비공식|모조|카피|복제',
    'kw_china': r'중국|알리|테무|타오바오|1688|해외\s*직구',
    'kw_bulk': r'대량|다량|도매|일괄|여러\s*개|재고\s*많|수량\s*많|\d+\s*개\s*있',
    'kw_unsure': r'모름|모릅니다|확인\s*불가|정품\s*여부|정가품|구분\s*못',
}
KW_RE = {k: re.compile(v, re.I) for k, v in KW.items()}
CHARS = {'치이카와': r'치이카와|치이까와', '하치와레': r'하치와레|하치', '우사기': r'우사기'}


def title_chars(t):
    return {c for c, p in CHARS.items() if re.search(p, t)}


def title_features(t):
    t = t or ''
    f = {k: int(bool(r.search(t))) for k, r in KW_RE.items()}
    # '정품 아님', '가품 아님' 같은 부정 표현은 가품 키워드로 세지 않는다
    if re.search(r'가품\s*(아님|아닙니다|x|X)', t):
        f['kw_fake'] = 0
    f['title_len'] = len(t)
    return f


# ---------------------------------------------------------------- 이미지 신호
def dhash(im, size=8):
    """차이 해시 64비트. 공식 사진을 그대로(또는 살짝 줄이거나 압축해서) 올린 경우 거리가 0~10."""
    g = im.convert('L').resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits)            # uint8[8]


def hash_dist(h, H):
    """h: uint8[8], H: uint8[N,8] -> 해밍 거리 배열 [N]"""
    if H is None or len(H) == 0:
        return np.array([64])
    return np.unpackbits(np.bitwise_xor(H, h[None]), axis=1).sum(1)


def white_border_ratio(im, thr=235):
    """테두리 10% 영역에서 거의 흰색인 픽셀 비율"""
    a = np.asarray(im.convert('RGB').resize((96, 96)), dtype=np.uint8)
    b = 10
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    return float((border.min(1) >= thr).mean())


# ---------------------------------------------------------------- 특징 계산
def listing_features(embs, hashes, whites, price, title, jan, ctx):
    """
    embs   : np.float32[n, d]  매물 사진 임베딩 (정규화된 것)
    hashes : list of uint8[8]  매물 사진 dhash
    whites : list of float     매물 사진 흰 배경 비율
    jan    : 비교할 상품 (None 이면 모델 1등 상품)
    ctx    : dict(W=np[C,d], jans, classes, temp, official_hashes=np[N,8],
                  official_price={jan: krw}, price_stats={jan: (mean_log, std_log, n)})
    반환: (features dict, info dict)
    """
    W, jans, classes = ctx['W'], ctx['jans'], ctx['classes']
    n = len(embs)
    f = {k: float('nan') for k in FEATURES}
    info = {}
    if n:
        cos = embs @ W.T                                       # [n, C]
        top1 = cos.argmax(1)
        f['n_pred_jans'] = len(set(top1.tolist()))
        if jan is None or jan not in ctx['jidx']:
            # 사진별 1등 중 가장 많이 나온 상품, 동률이면 유사도가 큰 쪽
            vals, cnt = np.unique(top1, return_counts=True)
            best = vals[np.lexsort((-cos.max(0)[vals], -cnt))[0]]
            jan = jans[int(best)]
        j = ctx['jidx'][jan]
        z = cos / ctx.get('temp', 0.05)
        prob = np.exp(z - z.max(1, keepdims=True)); prob /= prob.sum(1, keepdims=True)
        k = int(cos[:, j].argmax())
        f['match_cos'] = float(cos[k, j])
        f['match_prob'] = float(prob[k, j])
        if n > 1:
            s = embs @ embs.T
            f['photo_consistency'] = float((s.sum() - n) / (n * (n - 1)))
        else:
            f['photo_consistency'] = 1.0
        d = [int(hash_dist(h, ctx.get('official_hashes')).min()) for h in hashes]
        f['reuse_min_dist'] = float(min(d))
        f['reuse_count'] = float(sum(x <= 10 for x in d))
        f['white_bg_max'] = float(max(whites))
    f['n_photos'] = float(n)
    info['jan'] = jan

    off = ctx['official_price'].get(jan) if jan else None
    if price and price > 0 and off:
        f['price_log_ratio'] = math.log(price / off)
    st = ctx['price_stats'].get(jan) if jan else None
    if price and price > 0 and st and st[2] >= 5 and st[1] > 0:
        f['price_z'] = (math.log(price) - st[0]) / st[1]
    f.update(title_features(title))
    tc = title_chars(title or '')
    f['multi_char'] = int(len(tc) >= 2)
    pred_char = classes.get(jan, {}).get('character') if jan else None
    f['char_mismatch'] = int(bool(tc) and pred_char is not None and pred_char not in tc)
    info['official_price'] = off
    return f, info


def to_row(f):
    return np.array([f.get(k, float('nan')) for k in FEATURES], dtype=np.float32)


# ---------------------------------------------------------------- 규칙 점수 (베이스라인 + 라벨링 힌트)
def rule_level(f):
    s = 0
    r = f.get('price_log_ratio', float('nan'))
    if not math.isnan(r):
        if r < math.log(0.35): s += 2
        elif r < math.log(0.6): s += 1
    if f.get('reuse_count', 0) >= 1 and f.get('n_photos', 0) <= f.get('reuse_count', 0): s += 2   # 사진이 전부 공식 사진
    elif f.get('reuse_count', 0) >= 1: s += 1
    if f.get('kw_fake'): s += 2
    if f.get('kw_china'): s += 1
    if f.get('kw_bulk') and f.get('kw_new'): s += 1
    if f.get('kw_unsure'): s += 1
    if f.get('char_mismatch'): s += 1
    mc = f.get('match_cos', float('nan'))
    if not math.isnan(mc) and mc < 0.5: s += 1
    return 0 if s <= 1 else 1 if s <= 3 else 2


# ---------------------------------------------------------------- 이유 문장
def reason_text(name, f, info):
    v = f.get(name, float('nan'))
    if isinstance(v, float) and math.isnan(v):
        return None
    if name == 'price_log_ratio':
        pct = round(math.exp(v) * 100)
        return f'공식 판매가의 {pct}% 가격이에요' if pct < 100 else None
    if name == 'price_z':
        return '같은 상품 매물보다 눈에 띄게 싸요' if v < -1 else None
    if name in ('reuse_count', 'reuse_min_dist'):
        return '공식 사진을 그대로 쓴 사진이 있어요 (실물 사진 확인 필요)' if f.get('reuse_count', 0) >= 1 else None
    if name == 'white_bg_max':
        return '쇼핑몰 캡처처럼 보이는 사진이 있어요' if v > 0.85 else None
    if name == 'match_cos':
        return '사진이 이 상품과 조금 달라 보여요' if v < 0.6 else None
    if name == 'photo_consistency':
        return '사진마다 다른 물건처럼 보여요' if v < 0.5 else None
    if name == 'n_pred_jans':
        return '사진마다 다른 상품으로 인식돼요' if v >= 2 else None
    if name == 'n_photos':
        return '사진이 1장뿐이에요' if v <= 1 else None
    if name == 'char_mismatch':
        return '제목의 캐릭터와 사진 속 캐릭터가 달라요' if v else None
    if name == 'multi_char':
        return '여러 캐릭터 묶음 매물이에요' if v else None
    texts = {'kw_cheap': '제목에 급처 같은 표현이 있어요', 'kw_new': '새상품·미개봉을 강조해요',
             'kw_fake': '제목에 가품·비공식을 뜻하는 표현이 있어요', 'kw_china': '해외 직구·중국 관련 표현이 있어요',
             'kw_bulk': '같은 상품을 여러 개 팔아요', 'kw_unsure': '정품 여부를 모른다고 적혀 있어요',
             'kw_claim': '정품·공식을 강조해요'}
    if name in texts:
        return texts[name] if v else None
    return None


def explain(f, info, contrib, top=3):
    """contrib: 특징별 기여도 (위험 쪽으로 미는 값이 양수). 양수 큰 순서로 문장을 만든다."""
    order = np.argsort(-np.asarray(contrib))
    out, seen = [], set()
    for i in order:
        if contrib[i] <= 0:
            break
        t = reason_text(FEATURES[i], f, info)
        if t and t not in seen:
            out.append(t); seen.add(t)
        if len(out) >= top:
            break
    return out
