"""
학습 데이터 수집: 사이트 상품 목록(data/products.json, 305종)의 공식몰 사진을 상품별 폴더로 내려받는다.

  python collect_data.py                       # ../data/products.json 사용, dataset/ 에 저장
  python collect_data.py --max_imgs 8 --no_filter

결과
  dataset/<JAN>/0.jpg, 1.jpg ...   (0.jpg 는 항상 대표 사진)
  dataset/classes.json             {JAN: {name_ko, character, category}}

공식몰 상품 사진에는 여러 캐릭터 단체컷, 포장 사진, 뒷모습이 섞여 있다.
--filter(기본) 는 대표 사진과 DINOv2 특징이 비슷한 사진만 남겨서 그런 사진을 걸러낸다.
"""
import argparse, json, os, time, io
import urllib.request
from PIL import Image

UA = {'User-Agent': 'Mozilla/5.0 (class project dataset builder)'}


def get(url, timeout=20):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def product_images(official_url):
    """공식몰 상품 페이지의 .js 로 전체 이미지 목록을 얻는다"""
    j = json.loads(get(official_url.rstrip('/') + '.js'))
    out = []
    for u in j.get('images', []):
        u = 'https:' + u if u.startswith('//') else u
        out.append(u.split('?')[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--products', default='../data/products.json')
    ap.add_argument('--out', default='dataset')
    ap.add_argument('--max_imgs', type=int, default=8)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--no_filter', action='store_true')
    ap.add_argument('--sim', type=float, default=0.45, help='대표 사진과의 최소 코사인 유사도')
    args = ap.parse_args()

    products = json.load(open(args.products, encoding='utf-8'))
    os.makedirs(args.out, exist_ok=True)
    classes = {}
    for i, p in enumerate(products, 1):
        jan = p['jan']
        d = os.path.join(args.out, jan)
        classes[jan] = dict(name_ko=p['name_ko'], character=p['character'], category=p['category'])
        if os.path.isdir(d) and len(os.listdir(d)) > 0:
            continue
        try:
            urls = product_images(p['official_url'])
        except Exception as e:
            urls = p.get('images') or [p['image_url']]
            print(f'  [{jan}] 상품 페이지 실패({e}), 저장된 주소 {len(urls)}장 사용')
        os.makedirs(d, exist_ok=True)
        n = 0
        for u in urls[:args.max_imgs]:
            try:
                b = get(f'{u}?width={args.width}')
                im = Image.open(io.BytesIO(b)).convert('RGB')
                im.save(os.path.join(d, f'{n}.jpg'), quality=92)
                n += 1
            except Exception as e:
                print(f'  [{jan}] 이미지 실패 {u}: {e}')
            time.sleep(0.15)
        print(f'[{i}/{len(products)}] {jan} {p["name_ko"][:30]} -> {n}장')
    json.dump(classes, open(os.path.join(args.out, 'classes.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    if not args.no_filter:
        filter_dataset(args.out, args.sim)


def filter_dataset(root, sim_thr):
    """대표 사진(0.jpg)과 너무 다른 사진(단체컷, 포장, 설명 이미지)을 removed/ 로 옮긴다"""
    import torch, shutil
    from common import GoodsNet, open_rgb, eval_tensor
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = GoodsNet(1).to(dev).eval()
    rm_root = os.path.join(root, '_removed')
    kept = removed = 0
    for jan in sorted(os.listdir(root)):
        d = os.path.join(root, jan)
        if not os.path.isdir(d) or jan.startswith('_'):
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith('.jpg'))
        if len(files) <= 1:
            kept += len(files); continue
        x = torch.stack([eval_tensor(open_rgb(os.path.join(d, f))) for f in files]).to(dev)
        with torch.no_grad():
            e = net.embed(x)
        sims = (e @ e[0]).tolist()
        for f, s in zip(files, sims):
            if f != files[0] and s < sim_thr:
                os.makedirs(os.path.join(rm_root, jan), exist_ok=True)
                shutil.move(os.path.join(d, f), os.path.join(rm_root, jan, f))
                removed += 1
            else:
                kept += 1
    print(f'[filter] 남김 {kept}장, 제외 {removed}장 (dataset/_removed 에서 확인 가능)')


if __name__ == '__main__':
    main()
