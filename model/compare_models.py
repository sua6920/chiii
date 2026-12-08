"""
우리 모델 vs ResNet18 베이스라인 비교 (발표용 표와 그래프)

  python compare_models.py --ours model.pt --baseline resnet18_baseline.pt --data dataset --test test_real

두 모델을 같은 사진, 같은 전처리로 평가한다.
  - val: 학습에 안 쓴 공식 사진 (train.py 와 같은 시드로 나눈 것)
  - real: test_real/<JAN>/ 실사진. 서비스 품질은 이 값이 기준이다.
결과
  comparison.csv          모델별 Top-1/3/5, 캐릭터 정확도, 사진 1장 추론 시간, 파라미터 수
  comparison.png          막대그래프
  comparison_photos.csv   사진별로 두 모델의 예측을 나란히 (우리만 맞힌 사진 찾기)
"""
import argparse, csv, json, time
import torch
import torch.nn.functional as F
from common import GoodsNet, open_rgb, eval_tensor
from train import scan, split, real_pairs
from baseline_resnet18 import build


def load_ours(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = GoodsNet(len(ck['jans']), pretrained=False, backbone=ck['backbone'])
    net.load_state_dict(ck['state_dict']); net.eval().to(dev)
    W = F.normalize(net.weight.detach().float(), dim=-1)

    def score(x):
        e = F.normalize(net.embed(x) + net.embed(torch.flip(x, dims=[3])), dim=-1)
        return e.float() @ W.T
    return ck, net, score


def load_baseline(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = build(len(ck['jans']), pretrained=False)
    net.load_state_dict(ck['state_dict']); net.eval().to(dev)

    def score(x):          # 베이스라인은 TTA 없이 사진 그대로 1번만 추론
        return net(x).float().softmax(1)
    return ck, net, score


@torch.no_grad()
def run(score, jans, pairs, dev, bs=32):
    idx = {j: i for i, j in enumerate(jans)}
    preds, t = [], 0.0
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        x = torch.stack([eval_tensor(open_rgb(p)) for p, _ in chunk]).to(dev)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        s = score(x)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t += time.time() - t0
        preds += s.topk(5, 1).indices.cpu().tolist()
    return [[jans[k] for k in p] for p in preds], 1000 * t / max(len(pairs), 1)


def metrics(preds, pairs, classes):
    n = len(pairs)
    ch = lambda j: classes.get(j, {}).get('character')
    m = {f'top{k}': round(sum(j in p[:k] for p, (_, j) in zip(preds, pairs)) / n, 4) for k in (1, 3, 5)}
    m['character_acc'] = round(sum(ch(p[0]) == ch(j) for p, (_, j) in zip(preds, pairs)) / n, 4)
    m['n'] = n
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ours', default='model.pt')
    ap.add_argument('--baseline', default='resnet18_baseline.pt')
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--test', default='test_real')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes, jans, items = scan(args.data)
    _, val = split(items)
    sets = {'val (공식 사진)': [(p, j) for j, ps in val.items() for p in ps],
            'real (실사진)': real_pairs(args.test, set(jans))}
    sets = {k: v for k, v in sets.items() if v}

    models = {}
    ck, net, sc = load_ours(args.ours, dev); models['Ours (DINOv2 + CosFace + 실사진 증강)'] = (ck, net, sc)
    ck, net, sc = load_baseline(args.baseline, dev); models['Baseline (ResNet18 + Linear)'] = (ck, net, sc)

    rows, photo = [], {}
    for name, (ck, net, sc) in models.items():
        params = sum(p.numel() for p in net.parameters()) / 1e6
        for sname, pairs in sets.items():
            pairs = [(p, j) for p, j in pairs if j in set(ck['jans'])]
            preds, ms = run(sc, ck['jans'], pairs, dev)
            m = metrics(preds, pairs, classes)
            rows.append(dict(model=name, set=sname, **m, ms_per_image=round(ms, 1), params_M=round(params, 1)))
            for (p, j), pr in zip(pairs, preds):
                photo.setdefault((sname, p, j), {})[name] = pr[0]

    print(f'\n{"모델":38s} {"평가셋":12s}  Top-1  Top-3  Top-5  캐릭터  ms/장')
    for r in rows:
        print(f'{r["model"]:38s} {r["set"]:12s}  {r["top1"]:.3f}  {r["top3"]:.3f}  {r["top5"]:.3f}  {r["character_acc"]:.3f}  {r["ms_per_image"]}')

    with open('comparison.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    names = list(models)
    with open('comparison_photos.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['set', 'photo', 'true_jan', 'true_name'] + [f'{n} 예측' for n in names] + ['결과'])
        for (s, p, j), pr in sorted(photo.items()):
            ok = [pr.get(n) == j for n in names]
            tag = '둘 다 정답' if all(ok) else '우리만 정답' if ok[0] else '베이스라인만 정답' if ok[1] else '둘 다 오답'
            w.writerow([s, p, j, classes.get(j, {}).get('name_ko', '')] + [pr.get(n) for n in names] + [tag])
    json.dump(rows, open('comparison.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        labels = [f'{s.split()[0]} {k}' for s in sets for k in ('top1', 'top5')]
        x = np.arange(len(labels)); wdt = 0.38
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (n, color) in enumerate(zip(names, ['#f29bb1', '#b8b8b8'])):
            vals = [next(r[k] for r in rows if r['model'] == n and r['set'] == s) for s in sets for k in ('top1', 'top5')]
            b = ax.bar(x + (i - 0.5) * wdt, vals, wdt, label=n.split(' (')[0], color=color)
            ax.bar_label(b, fmt='%.2f', fontsize=8)
        ax.set_xticks(x, labels); ax.set_ylim(0, 1.08); ax.set_ylabel('accuracy')
        ax.set_title('Ours vs ResNet18 baseline'); ax.legend(loc='lower right')
        plt.tight_layout(); plt.savefig('comparison.png', dpi=150)
    except Exception as e:
        print('그래프 생략:', e)
    print('\n[saved] comparison.csv, comparison_photos.csv, comparison.json, comparison.png')


if __name__ == '__main__':
    main()
