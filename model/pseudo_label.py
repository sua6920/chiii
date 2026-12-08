"""
번개장터 실사진 의사 라벨링 (pseudo-labeling)

학습된 모델로 번개장터 매물 사진을 예측하고, '확실한 것'만 골라 정답 라벨을 붙여 학습 데이터에 추가한다.
공식몰 흰 배경 사진만 보고 배운 모델이 실제 폰 사진(배경, 조명, 비닐 포장)에 익숙해지게 하는 단계다.

  python pseudo_label.py --model model.pt
  python train.py --data dataset --extra dataset_real --epochs 30     # 실사진 섞어서 다시 학습
  (원하면 새 model.pt 로 pseudo_label.py 를 한 번 더 -> 2라운드)

'확실한 것' 기준 (세 가지를 모두 만족)
  1) 모델 1등 확률 >= --thr (기본 0.6)
  2) 매물 제목의 캐릭터와 모델이 예측한 상품의 캐릭터가 같다
     (제목에 '하치와레'만 있으면 하치와레, '우사기'만 있으면 우사기, 둘 다 없으면 치이카와. 둘 다 있으면 여러 개라 제외)
  3) 한 매물 안에서 통과한 사진들이 모두 같은 상품을 가리킨다
상품마다 최대 --max_per_class 장까지만 담아 특정 상품에 치우치지 않게 한다.

결과
  dataset_real/<JAN>/bj_<pid>_<n>.jpg   추가 학습 데이터
  pseudo_labels.csv                    사진별 예측·확률·제목
  review.html                          상품별로 공식 사진 옆에 붙은 실사진을 보여주는 검수 페이지
                                       (틀린 사진은 dataset_real 에서 지우면 된다)
"""
import argparse, csv, html, json, os, re, shutil, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
from common import GoodsNet, open_rgb, eval_tensor

MEDIA = 'https://media.bunjang.co.kr/product/'
OTHER = re.compile(r'모몽가|쿠리만쥬|쿠리만주|랏코|시사|고블린|갑옷|라멘|밤만쥬|후루혼야|카니|농담곰|산리오|포켓몬|스누피|미피')


def title_char(t):
    h, u = '하치와레' in t, '우사기' in t
    if OTHER.search(t) or (h and u):
        return None
    return '하치와레' if h else '우사기' if u else '치이카와'


def fetch(args):
    url, path = args
    if os.path.exists(path):
        return path
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://m.bunjang.co.kr/'})
        b = urllib.request.urlopen(req, timeout=15).read()
        if len(b) < 2000:
            return None
        with open(path, 'wb') as f:
            f.write(b)
        return path
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model.pt')
    ap.add_argument('--listings', default='bunjang_listings.json')
    ap.add_argument('--data', default='dataset', help='공식 사진 폴더 (검수 페이지에 비교용으로 표시)')
    ap.add_argument('--out', default='dataset_real')
    ap.add_argument('--cache', default='bj_cache')
    ap.add_argument('--imgs_per_listing', type=int, default=3)
    ap.add_argument('--thr', type=float, default=0.6)
    ap.add_argument('--max_per_class', type=int, default=12)
    ap.add_argument('--temp', type=float, default=0.05)
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(args.model, map_location='cpu', weights_only=False)
    jans, classes = ck['jans'], ck['classes']
    net = GoodsNet(len(jans), pretrained=False, backbone=ck['backbone'])
    net.load_state_dict(ck['state_dict']); net.eval().to(dev)
    W = F.normalize(net.weight.detach().float(), dim=-1).to(dev)

    L = json.load(open(args.listings, encoding='utf-8'))['listings']
    L = [x for x in L if title_char(x['title'])]
    print(f'[listings] 캐릭터가 하나로 정해지는 매물 {len(L)}개')

    # ---- 사진 내려받기 (매물당 1~N번째 사진) ----
    os.makedirs(args.cache, exist_ok=True)
    jobs = []
    for x in L:
        for n in range(1, args.imgs_per_listing + 1):
            jobs.append((MEDIA + x['img'].replace('_1_', f'_{n}_') + '_w720.jpg',
                         os.path.join(args.cache, f"{x['pid']}_{n}.jpg")))
    with ThreadPoolExecutor(16) as ex:
        got = list(ex.map(fetch, jobs))
    have = set(p for p in got if p)
    print(f'[download] {len(have)}/{len(jobs)}장')

    # ---- 예측 ----
    rows = []
    paths = sorted(have)
    for i in range(0, len(paths), 64):
        batch, ims = [], []
        for p in paths[i:i + 64]:
            try:
                ims.append(eval_tensor(open_rgb(p))); batch.append(p)
            except Exception:
                pass
        if not ims:
            continue
        x = torch.stack(ims).to(dev)
        with torch.no_grad():
            e = F.normalize(net.embed(x) + net.embed(torch.flip(x, dims=[3])), dim=-1)
            prob = torch.softmax((e @ W.T) / args.temp, dim=1)
        top = prob.topk(2, dim=1)
        for p, v, ix in zip(batch, top.values.tolist(), top.indices.tolist()):
            rows.append(dict(path=p, pid=os.path.basename(p).split('_')[0], n=os.path.basename(p).split('_')[1].split('.')[0],
                             jan=jans[ix[0]], p1=v[0], jan2=jans[ix[1]], p2=v[1]))
    meta = {str(x['pid']): x for x in L}

    # ---- 확실한 것만 고르기 ----
    by_listing = defaultdict(list)
    for r in rows:
        t = meta[r['pid']]['title']
        r['title'] = t
        r['ok'] = r['p1'] >= args.thr and classes[r['jan']]['character'] == title_char(t)
        by_listing[r['pid']].append(r)
    cand = defaultdict(list)
    for pid, rs in by_listing.items():
        good = [r for r in rs if r['ok']]
        if not good:
            continue
        top_jan, cnt = Counter(r['jan'] for r in good).most_common(1)[0]
        if cnt != len(good):           # 한 매물 안에서 서로 다른 상품을 가리키면 버린다
            for r in rs: r['ok'] = False
            continue
        for r in good:
            cand[top_jan].append(r)

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    added = Counter()
    for jan, rs in cand.items():
        rs.sort(key=lambda r: -r['p1'])
        used_pid = Counter()
        for r in rs:
            if added[jan] >= args.max_per_class:
                r['ok'] = False; continue
            if used_pid[r['pid']] >= 2:            # 한 매물에서 최대 2장
                r['ok'] = False; continue
            d = os.path.join(args.out, jan); os.makedirs(d, exist_ok=True)
            shutil.copy(r['path'], os.path.join(d, f"bj_{r['pid']}_{r['n']}.jpg"))
            r['added'] = True; added[jan] += 1; used_pid[r['pid']] += 1

    with open('pseudo_labels.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['photo', 'listing_title', 'pred_jan', 'pred_name', 'prob', 'second_jan', 'second_prob', 'added'])
        for r in sorted(rows, key=lambda r: (r['pid'], r['n'])):
            w.writerow([os.path.basename(r['path']), r['title'], r['jan'], classes[r['jan']]['name_ko'], round(r['p1'], 3),
                        r['jan2'], round(r['p2'], 3), int(r.get('added', False))])

    write_review(args, added, classes)
    n_cls = len(added)
    print(f'[result] 실사진 {sum(added.values())}장 추가, 상품 {n_cls}/{len(jans)}종에 분포 -> {args.out}/')
    print('  review.html 을 열어 공식 사진과 다른 실사진이 섞였는지 확인하고, 틀린 사진은 dataset_real 에서 지우세요.')


def write_review(args, added, classes):
    parts = ['<meta charset="utf-8"><title>pseudo label review</title><style>body{font-family:sans-serif;margin:20px}'
             '.row{display:flex;gap:6px;align-items:center;border-bottom:1px solid #eee;padding:8px 0}'
             '.row img{height:110px;border-radius:6px}.off{outline:3px solid #e5738f}.name{width:220px;font-size:13px}</style>'
             '<h2>의사 라벨 검수 (분홍 테두리 = 공식 사진)</h2>']
    for jan in sorted(added, key=lambda j: -added[j]):
        d = os.path.join(args.out, jan)
        off = os.path.join(args.data, jan, '0.jpg')
        imgs = ''.join(f'<img src="{html.escape(os.path.join(d, f))}" title="{html.escape(f)}">' for f in sorted(os.listdir(d)))
        parts.append(f'<div class="row"><div class="name"><b>{html.escape(classes[jan]["name_ko"])}</b><br>{jan} · {added[jan]}장</div>'
                     f'<img class="off" src="{html.escape(off)}">{imgs}</div>')
    open('review.html', 'w', encoding='utf-8').write('\n'.join(parts))


if __name__ == '__main__':
    main()
