"""
치이카와 굿즈 인식 기본 모델 학습 (305종, JAN 단위)

1) 베이스라인: 사전학습 DINOv2 특징 + 상품별 평균 벡터(프로토타입) 최근접 -> 학습 없이 성능 측정
2) 파인튜닝: DINOv2 마지막 블록 일부 + 코사인 분류 헤드, 실사진처럼 만드는 강한 증강
결과는 model.pt (가중치 + 상품 목록 + 프로토타입) 와 train_report.json 으로 저장

  python train.py --data dataset --epochs 30
  python train.py --data dataset --real_test test_real     # 실사진 테스트 폴더(test_real/<JAN>/*.jpg)가 있으면 같이 평가
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from common import GoodsNet, TrainAug, open_rgb, eval_tensor, BACKBONE


def scan(root):
    classes = json.load(open(os.path.join(root, 'classes.json'), encoding='utf-8'))
    jans = sorted(j for j in classes if os.path.isdir(os.path.join(root, j)) and os.listdir(os.path.join(root, j)))
    items = {j: sorted(os.path.join(root, j, f) for f in os.listdir(os.path.join(root, j)) if f.lower().endswith(('.jpg', '.png', '.webp'))) for j in jans}
    return classes, jans, items


def split(items, seed=0):
    """상품마다 사진이 3장 이상이면 대표 사진이 아닌 1장을 검증용으로 뺀다"""
    rng = random.Random(seed)
    train, val = {}, {}
    for j, fs in items.items():
        if len(fs) >= 3:
            v = rng.choice(fs[1:])
            val[j] = [v]; train[j] = [f for f in fs if f != v]
        else:
            train[j] = fs
    return train, val


class BalancedAug(Dataset):
    """에폭마다 상품별로 per_class 장씩 증강 이미지를 뽑는다 (사진 수가 적은 상품도 공평하게)
    extra(번개장터 실사진)가 있는 상품은 절반 확률로 실사진을 뽑고, 실사진은 배경 합성 없이 가볍게만 증강한다."""

    def __init__(self, train, jans, per_class, bg_pool, extra=None, p_real=0.5):
        self.train, self.jans, self.per = train, jans, per_class
        self.extra, self.p_real = extra or {}, p_real
        self.idx = {j: i for i, j in enumerate(jans)}
        self.cache = {}
        self.aug = TrainAug(bg_pool)
        self.aug_real = TrainAug(None, p_bg=0.0)

    def __len__(self):
        return len(self.jans) * self.per

    def _img(self, p):
        if p not in self.cache:
            self.cache[p] = open_rgb(p)
        return self.cache[p]

    def __getitem__(self, i):
        j = self.jans[i // self.per]
        if self.extra.get(j) and random.random() < self.p_real:
            return self.aug_real(open_rgb(random.choice(self.extra[j]))), self.idx[j]
        p = random.choice(self.train[j])
        return self.aug(self._img(p)), self.idx[j]


@torch.no_grad()
def embed_paths(net, paths, dev, bs=64, flip=True):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([eval_tensor(open_rgb(p)) for p in paths[i:i + bs]]).to(dev)
        with torch.autocast('cuda', enabled=dev == 'cuda'):
            e = net.embed(x).float()
            if flip:
                e = F.normalize(e + net.embed(torch.flip(x, dims=[3])).float(), dim=-1)
        out.append(e.cpu())
    return torch.cat(out)


def prototypes(net, train, jans, dev):
    P = []
    for j in jans:
        e = embed_paths(net, train[j], dev)
        P.append(F.normalize(e.mean(0), dim=0))
    return torch.stack(P)


def topk_acc(scores, labels, ks=(1, 5)):
    top = scores.topk(max(ks), dim=1).indices
    return {f'top{k}': float((top[:, :k] == labels[:, None]).any(1).float().mean()) for k in ks}


def eval_set(net, pairs, jans, dev, P=None, use_head=True):
    """pairs: [(path, jan)] -> top1/top5"""
    if not pairs:
        return None
    idx = {j: i for i, j in enumerate(jans)}
    paths = [p for p, _ in pairs]
    labels = torch.tensor([idx[j] for _, j in pairs])
    e = embed_paths(net, paths, dev)
    if use_head:
        W = F.normalize(net.weight.detach().float().cpu(), dim=-1)
        s = e @ W.T
    else:
        s = e @ P.T
    r = topk_acc(s, labels)
    r['n'] = len(pairs)
    return r


def scan_extra(root, jans):
    """dataset_real/<JAN>/*.jpg (의사 라벨 실사진)"""
    out = {}
    if root and os.path.isdir(root):
        for j in os.listdir(root):
            d = os.path.join(root, j)
            if j in jans and os.path.isdir(d):
                fs = [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
                if fs:
                    out[j] = fs
    return out


def real_pairs(root, jans):
    if not root or not os.path.isdir(root):
        return []
    out = []
    for j in sorted(os.listdir(root)):
        d = os.path.join(root, j)
        if j in jans and os.path.isdir(d):
            out += [(os.path.join(d, f), j) for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--real_test', default='test_real')
    ap.add_argument('--extra', default='', help='추가 실사진 학습 데이터 폴더 (pseudo_label.py 결과, 예: dataset_real)')
    ap.add_argument('--init', default='', help='이전 model.pt 에서 이어서 학습 (선택)')
    ap.add_argument('--out', default='model.pt')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--per_class', type=int, default=16, help='에폭당 상품별 증강 이미지 수')
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--unfreeze', type=int, default=4, help='학습할 마지막 ViT 블록 수')
    ap.add_argument('--lr_head', type=float, default=1e-3)
    ap.add_argument('--lr_backbone', type=float, default=2e-5)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--backbone', default=BACKBONE)
    ap.add_argument('--no_pretrained', action='store_true', help='(디버그용)')
    args = ap.parse_args()

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[device] {dev}' + (f' ({torch.cuda.get_device_name(0)})' if dev == 'cuda' else ''))

    classes, jans, items = scan(args.data)
    train, val = split(items)
    val_pairs = [(p, j) for j, ps in val.items() for p in ps]
    rp = real_pairs(args.real_test, set(jans))
    extra = scan_extra(args.extra, set(jans))
    print(f'[data] 상품 {len(jans)}종, 학습 사진 {sum(map(len, train.values()))}장, 검증 {len(val_pairs)}장, 실사진 테스트 {len(rp)}장')
    if extra:
        print(f'[data] 추가 실사진 {sum(map(len, extra.values()))}장 ({len(extra)}종)')

    net = GoodsNet(len(jans), pretrained=not args.no_pretrained, backbone=args.backbone).to(dev)
    if args.init:
        ck0 = torch.load(args.init, map_location='cpu', weights_only=False)
        if ck0['jans'] == jans:
            net.load_state_dict(ck0['state_dict']); print(f'[init] {args.init} 에서 이어서 학습')
        else:
            print('[init] 상품 목록이 달라 무시')
    report = dict(backbone=args.backbone, n_classes=len(jans), args=vars(args))

    # ---- 1) 베이스라인: 학습 없이 프로토타입 최근접 ----
    net.eval()
    P0 = prototypes(net, train, jans, dev)
    report['baseline'] = dict(val=eval_set(net, val_pairs, jans, dev, P0, use_head=False),
                              real=eval_set(net, rp, jans, dev, P0, use_head=False))
    print('[baseline] 사전학습 특징 + 최근접 프로토타입:', report['baseline'])

    # ---- 2) 파인튜닝 ----
    if not args.init:
        with torch.no_grad():
            net.weight.copy_(P0.to(dev))      # 헤드를 프로토타입으로 초기화하면 빨리 수렴
    net.freeze_except_last(args.unfreeze)
    bg_pool = [open_rgb(ps[0]).resize((256, 256)) for ps in list(train.values())[:120]]
    ds = BalancedAug(train, jans, args.per_class, bg_pool, extra)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=args.workers > 0)
    params = [{'params': [net.weight], 'lr': args.lr_head},
              {'params': [p for p in net.backbone.parameters() if p.requires_grad], 'lr': args.lr_backbone}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    total = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_head, args.lr_backbone], total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')

    best, history = -1, []
    for ep in range(1, args.epochs + 1):
        net.train(); t0 = time.time(); tl = tc = tn = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast('cuda', enabled=dev == 'cuda'):
                logits, _ = net(x, y)
                loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tc += ((logits + net.s * net.m * F.one_hot(y, logits.shape[1])).argmax(1) == y).sum().item(); tn += len(y)
        row = dict(epoch=ep, loss=tl / tn, train_acc=tc / tn, sec=round(time.time() - t0, 1))
        if ep % 5 == 0 or ep == args.epochs:
            net.eval()
            row['val'] = eval_set(net, val_pairs, jans, dev)
            row['real'] = eval_set(net, rp, jans, dev)
            score = (row['real'] or row['val'] or {'top1': row['train_acc']})['top1']
            if score >= best:
                best = score
                save(net, jans, classes, train, dev, args.out, args.backbone)
        history.append(row)
        print(row)
    report['history'] = history
    report['best_score'] = best
    json.dump(report, open(os.path.splitext(args.out)[0] + '_report.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'[done] best top1 {best:.3f} -> {args.out}')


def save(net, jans, classes, train, dev, path, backbone):
    net.eval()
    P = prototypes(net, train, jans, dev)       # 파인튜닝된 특징 기준 상품 대표 벡터 (매물 비교용)
    torch.save(dict(state_dict=net.state_dict(), jans=jans, classes=classes, prototypes=P,
                    backbone=backbone, version='goods-v1-' + time.strftime('%Y%m%d')), path)
    print(f'  [saved] {path}')


if __name__ == '__main__':
    main()
