"""
비교용 베이스라인: ImageNet 사전학습 ResNet18 + 흔한 분류 방식 그대로

일부러 손 안 대고 가장 기본적인 방식으로만 만든 모델이다 (우리 모델과 비교용).
  - 증강: Resize + 랜덤 뒤집기만. 배경 합성, 비닐 반사광, 색 변형, JPEG 압축 같은 거 없음
  - 샘플링: 그냥 DataLoader shuffle (상품마다 사진 수가 달라도 신경 안 씀)
  - 학습률: 고정값, 스케줄러 없음
  - 추론: 사진 그대로 1번 통과 (뒤집어서 평균내는 TTA 없음)

  python baseline_resnet18.py --data dataset --real_test test_real --epochs 30
결과: resnet18_baseline.pt, resnet18_baseline_report.json
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
from common import open_rgb, MEAN, STD, IMG
from train import scan, split, real_pairs

AUG = T.Compose([T.Resize((IMG, IMG)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
PLAIN = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])


class PlainDS(Dataset):
    def __init__(self, train, jans):
        idx = {j: i for i, j in enumerate(jans)}
        self.items = [(p, idx[j]) for j, ps in train.items() for p in ps]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return AUG(open_rgb(p)), y


def build(n_classes, pretrained=True):
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


@torch.no_grad()
def predict(net, paths, dev, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([PLAIN(open_rgb(p)) for p in paths[i:i + bs]]).to(dev)
        out.append(net(x).float().softmax(1).cpu())
    return torch.cat(out)


def evaluate(net, pairs, jans, dev):
    if not pairs:
        return None
    idx = {j: i for i, j in enumerate(jans)}
    s = predict(net, [p for p, _ in pairs], dev)
    y = torch.tensor([idx[j] for _, j in pairs])
    top = s.topk(5, 1).indices
    return {f'top{k}': round(float((top[:, :k] == y[:, None]).any(1).float().mean()), 4) for k in (1, 3, 5)} | {'n': len(pairs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--real_test', default='test_real')
    ap.add_argument('--out', default='resnet18_baseline.pt')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--no_pretrained', action='store_true', help='(디버그용, 인터넷 안 될 때)')
    args = ap.parse_args()

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes, jans, items = scan(args.data)
    train, val = split(items)                 # train.py 와 같은 시드 -> 같은 검증 사진
    val_pairs = [(p, j) for j, ps in val.items() for p in ps]
    rp = real_pairs(args.real_test, set(jans))
    print(f'[data] 상품 {len(jans)}종, 학습 {sum(map(len, train.values()))}장, 검증 {len(val_pairs)}장, 실사진 테스트 {len(rp)}장')

    net = build(len(jans), pretrained=not args.no_pretrained).to(dev)
    dl = DataLoader(PlainDS(train, jans), batch_size=args.bs, shuffle=True, num_workers=args.workers)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    history, best = [], -1
    for ep in range(1, args.epochs + 1):
        net.train(); t0 = time.time(); tl = tc = tn = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            logits = net(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(y); tc += (logits.argmax(1) == y).sum().item(); tn += len(y)
        row = dict(epoch=ep, loss=round(tl / tn, 4), train_acc=round(tc / tn, 4), sec=round(time.time() - t0, 1))
        if ep % 5 == 0 or ep == args.epochs:
            net.eval()
            row['val'] = evaluate(net, val_pairs, jans, dev)
            row['real'] = evaluate(net, rp, jans, dev)
            score = (row['real'] or row['val'] or {'top1': row['train_acc']})['top1']
            if score >= best:
                best = score
                torch.save(dict(state_dict=net.state_dict(), jans=jans, classes=classes, arch='resnet18-linear',
                                version='resnet18-baseline-' + time.strftime('%Y%m%d')), args.out)
                print(f'  [saved] {args.out}')
        history.append(row)
        print(row)
    json.dump(dict(model='ResNet18 (ImageNet) + Linear + CE, 기본 증강', args=vars(args), history=history, best_score=best),
              open(os.path.splitext(args.out)[0] + '_report.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'[done] best top1 {best:.3f} -> {args.out}')
    print('  다음: python compare_models.py --ours model.pt --baseline resnet18_baseline.pt')


if __name__ == '__main__':
    main()
