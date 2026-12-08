"""
실사진 테스트 평가 (보고서용)

  python evaluate.py --model model.pt --test test_real

test_real/<JAN>/*.jpg 구조. 팀원이 직접 찍은 사진이나 번개장터·크림 사진을 정답 JAN 폴더에 넣는다.
출력
  - 전체 Top-1 / Top-3 / Top-5 정확도
  - 캐릭터별 정확도, 캐릭터는 맞췄지만 상품(버전)을 틀린 비율
  - eval_predictions.csv: 사진별 예측 (구글 렌즈 결과를 옆 칸에 적어 비교표로 쓰기 좋다)
"""
import argparse, csv, os
import torch
import torch.nn.functional as F
from common import GoodsNet, open_rgb, eval_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='model.pt')
    ap.add_argument('--test', default='test_real')
    ap.add_argument('--csv', default='eval_predictions.csv')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(args.model, map_location='cpu', weights_only=False)
    jans, classes = ck['jans'], ck['classes']
    net = GoodsNet(len(jans), pretrained=False, backbone=ck['backbone'])
    net.load_state_dict(ck['state_dict']); net.eval().to(dev)
    W = F.normalize(net.weight.detach().float(), dim=-1)
    idx = {j: i for i, j in enumerate(jans)}
    ch = lambda j: classes.get(j, {}).get('character', '?')

    rows, hit = [], {1: 0, 3: 0, 5: 0}
    by_char = {}
    for j in sorted(os.listdir(args.test)):
        d = os.path.join(args.test, j)
        if not os.path.isdir(d):
            continue
        if j not in idx:
            print(f'[skip] {j} 는 모델 상품 목록에 없음'); continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                continue
            x = eval_tensor(open_rgb(os.path.join(d, f)))[None].to(dev)
            with torch.no_grad():
                e = F.normalize(net.embed(x) + net.embed(torch.flip(x, dims=[3])), dim=-1)[0]
            top = (e @ W.T).topk(5).indices.tolist()
            preds = [jans[i] for i in top]
            for k in hit:
                hit[k] += j in preds[:k]
            c = by_char.setdefault(ch(j), dict(n=0, top1=0, char_ok=0))
            c['n'] += 1; c['top1'] += preds[0] == j; c['char_ok'] += ch(preds[0]) == ch(j)
            rows.append([f'{j}/{f}', j, classes[j]['name_ko'], preds[0], classes[preds[0]]['name_ko'],
                         int(preds[0] == j), int(j in preds[:5]), ''])
    n = len(rows)
    if not n:
        print('테스트 사진이 없다'); return
    print(f'[전체] {n}장  Top-1 {hit[1]/n:.3f}  Top-3 {hit[3]/n:.3f}  Top-5 {hit[5]/n:.3f}')
    for c, v in by_char.items():
        print(f'  {c}: {v["n"]}장  상품 정확도 {v["top1"]/v["n"]:.3f}  캐릭터 정확도 {v["char_ok"]/v["n"]:.3f}')
    with open(args.csv, 'w', newline='', encoding='utf-8-sig') as fp:
        w = csv.writer(fp)
        w.writerow(['photo', 'true_jan', 'true_name', 'pred_jan', 'pred_name', 'top1_correct', 'top5_correct', 'google_lens_result'])
        w.writerows(rows)
    print(f'[saved] {args.csv}')


if __name__ == '__main__':
    main()
