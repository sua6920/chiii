"""
1단계. 번개장터 매물마다 위험도 특징을 계산한다.

  python risk_features.py --model model.pt

입력
  bunjang_listings.json    수집해 둔 매물 목록 (pid, 제목, 가격, 사진)
  ../data/products.json    상품별 공식 판매가
  dataset/<JAN>/*.jpg      공식 사진 (퍼온 사진 탐지용 해시)
  bj_cache/                pseudo_label.py 가 받아둔 매물 사진 (없으면 새로 받음)

결과
  risk_features.csv        매물 1개 = 1줄, FEATURES 전부 + 매칭된 상품
  risk_ctx.npz             서버가 같은 특징을 계산하는 데 필요한 값 (공식 사진 해시, 가격 통계)
"""
import argparse, csv, json, math, os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from common import GoodsNet, open_rgb, eval_tensor
from pseudo_label import fetch, MEDIA
from risk_common import FEATURES, dhash, white_border_ratio, listing_features, rule_level


def load_model(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = GoodsNet(len(ck['jans']), pretrained=False, backbone=ck['backbone'])
    net.load_state_dict(ck['state_dict']); net.eval().to(dev)
    W = F.normalize(net.weight.detach().float(), dim=-1).cpu().numpy()
    return ck, net, W


@torch.no_grad()
def embed_paths(net, paths, dev, bs=64):
    """경로 목록 -> {path: (emb, hash, white)}"""
    out = {}
    for i in range(0, len(paths), bs):
        ims, ok = [], []
        for p in paths[i:i + bs]:
            try:
                im = open_rgb(p)
                ims.append(eval_tensor(im)); ok.append((p, dhash(im), white_border_ratio(im)))
            except Exception:
                pass
        if not ims:
            continue
        x = torch.stack(ims).to(dev)
        e = F.normalize(net.embed(x) + net.embed(torch.flip(x, dims=[3])), dim=-1).cpu().numpy()
        for (p, h, w), v in zip(ok, e):
            out[p] = (v, h, w)
    return out


def official_prices(products_path):
    P = json.load(open(products_path, encoding='utf-8'))
    out = {}
    for p in P:
        offs = [o['price_krw'] for o in p.get('offers', []) if o.get('price_krw')]
        off = [o['price_krw'] for o in p.get('offers', []) if o.get('price_krw') and o.get('is_official')]
        if off or offs:
            out[p['jan']] = min(off or offs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model.pt')
    ap.add_argument('--listings', default='bunjang_listings.json')
    ap.add_argument('--products', default='../data/products.json')
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--cache', default='bj_cache')
    ap.add_argument('--imgs_per_listing', type=int, default=5)
    ap.add_argument('--match_thr', type=float, default=0.6, help='가격 통계에 넣을 최소 매칭 유사도')
    ap.add_argument('--out', default='risk_features.csv')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck, net, W = load_model(args.model, dev)
    jans, classes = ck['jans'], ck['classes']
    jidx = {j: i for i, j in enumerate(jans)}

    # ---- 공식 사진 해시 ----
    off_paths = []
    for j in jans:
        d = os.path.join(args.data, j)
        if os.path.isdir(d):
            off_paths += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    off_h = []
    for p in off_paths:
        try:
            off_h.append(dhash(open_rgb(p)))
        except Exception:
            pass
    off_h = np.stack(off_h) if off_h else np.zeros((0, 8), np.uint8)
    print(f'[official] 공식 사진 해시 {len(off_h)}개')

    # ---- 매물 사진 ----
    L = json.load(open(args.listings, encoding='utf-8'))['listings']
    os.makedirs(args.cache, exist_ok=True)
    jobs = [(MEDIA + x['img'].replace('_1_', f'_{n}_') + '_w720.jpg', os.path.join(args.cache, f"{x['pid']}_{n}.jpg"))
            for x in L for n in range(1, args.imgs_per_listing + 1)]
    with ThreadPoolExecutor(16) as ex:
        got = [p for p in ex.map(fetch, jobs) if p]
    print(f'[download] 매물 사진 {len(got)}장')
    E = embed_paths(net, got, dev)

    ctx = dict(W=W, jans=jans, classes=classes, jidx=jidx, temp=0.05, official_hashes=off_h,
               official_price=official_prices(args.products), price_stats={})

    def feats(x):
        ps = [os.path.join(args.cache, f"{x['pid']}_{n}.jpg") for n in range(1, args.imgs_per_listing + 1)]
        ps = [p for p in ps if p in E]
        embs = np.stack([E[p][0] for p in ps]) if ps else np.zeros((0, W.shape[1]), np.float32)
        return listing_features(embs, [E[p][1] for p in ps], [E[p][2] for p in ps], x.get('price'), x.get('title'), None, ctx), len(ps)

    # 1차: 매칭만 해서 상품별 가격 분포를 구한다
    logp = defaultdict(list)
    first = []
    for x in L:
        (f, info), n = feats(x)
        first.append((x, f, info, n))
        if n and x.get('price', 0) > 0 and f['match_cos'] >= args.match_thr:
            logp[info['jan']].append(math.log(x['price']))
    ctx['price_stats'] = {j: (float(np.mean(v)), float(np.std(v)), len(v)) for j, v in logp.items()}

    # 2차: 가격 z-score 까지 포함해 다시 계산
    rows = []
    for x, _, _, n in first:
        if n == 0:
            continue
        (f, info), _ = feats(x)
        rows.append(dict(pid=x['pid'], title=x['title'], price=x.get('price'), status=x.get('status', ''),
                         img=x['img'], jan=info['jan'], name=classes.get(info['jan'], {}).get('name_ko', ''),
                         official_price=info['official_price'] or '', rule=rule_level(f),
                         **{k: ('' if isinstance(f[k], float) and math.isnan(f[k]) else round(float(f[k]), 4)) for k in FEATURES}))

    cols = ['pid', 'title', 'price', 'status', 'img', 'jan', 'name', 'official_price', 'rule'] + FEATURES
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as fo:
        w = csv.DictWriter(fo, fieldnames=cols); w.writeheader(); w.writerows(rows)

    ps = ctx['price_stats']
    np.savez_compressed('risk_ctx.npz', official_hashes=off_h,
                        op_jan=np.array(list(ctx['official_price'].keys())), op_val=np.array(list(ctx['official_price'].values()), np.float64),
                        ps_jan=np.array(list(ps.keys())), ps_val=np.array(list(ps.values()), np.float64).reshape(-1, 3),
                        model_version=np.array(ck['version']))
    from collections import Counter
    c = Counter(r['rule'] for r in rows)
    print(f'[result] 매물 {len(rows)}개 -> {args.out}')
    print(f'  규칙 기준 분포 (참고용): 정상 {c[0]} / 주의 {c[1]} / 위험 {c[2]}')
    print('  다음: python make_label_page.py  -> label.html 에서 라벨링')


if __name__ == '__main__':
    main()
