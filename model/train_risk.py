"""
3단계. 위험도 모델 학습 (B안: 사람이 단 라벨로 학습하는 약한 지도학습)

  python train_risk.py --features risk_features.csv --labels labels.csv

비교하는 세 모델
  rule      규칙 점수 (risk_common.rule_level). 학습 없음, 베이스라인
  logistic  로지스틱 회귀 (결측값은 중앙값, 표준화)
  lgbm      LightGBM 다중분류 (결측값 그대로 처리, 클래스 불균형 보정)
5겹 교차검증으로 macro F1, 위험 재현율, 혼동행렬을 비교하고 lgbm 을 전체 데이터로 다시 학습해 저장한다.

결과
  risk_model.joblib       서버용 (모델, 특징 순서, 공식 사진 해시, 가격 통계)
  risk_report.json        교차검증 결과
  risk_importance.png     특징 중요도 그래프 (발표용)
"""
import argparse, csv, json, math
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix, recall_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from risk_common import FEATURES, LEVELS, rule_level

LGB_PARAMS = dict(objective='multiclass', n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=8,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, class_weight='balanced',
                  verbose=-1, random_state=0)


def load(features, labels):
    lab = {}
    for r in csv.DictReader(open(labels, encoding='utf-8-sig')):
        v = int(r['label'])
        if v in (0, 1, 2):
            lab[r['pid']] = v
    X, y, rules, meta = [], [], [], []
    for r in csv.DictReader(open(features, encoding='utf-8-sig')):
        if r['pid'] not in lab:
            continue
        f = {k: (float(r[k]) if r[k] != '' else float('nan')) for k in FEATURES}
        X.append([f[k] for k in FEATURES]); y.append(lab[r['pid']]); rules.append(rule_level(f)); meta.append(r)
    return np.array(X, np.float32), np.array(y), np.array(rules), meta


def scores(y, p):
    return dict(macro_f1=round(f1_score(y, p, average='macro', labels=[0, 1, 2], zero_division=0), 4),
                accuracy=round(accuracy_score(y, p), 4),
                risk_recall=round(recall_score(y, p, labels=[2], average='macro', zero_division=0), 4),
                confusion=confusion_matrix(y, p, labels=[0, 1, 2]).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='risk_features.csv')
    ap.add_argument('--labels', default='labels.csv')
    ap.add_argument('--ctx', default='risk_ctx.npz')
    ap.add_argument('--out', default='risk_model.joblib')
    args = ap.parse_args()

    X, y, rules, meta = load(args.features, args.labels)
    cnt = np.bincount(y, minlength=3)
    print(f'[data] 라벨 {len(y)}개  정상 {cnt[0]} / 주의 {cnt[1]} / 위험 {cnt[2]}')
    if cnt.min() < 3:
        raise SystemExit('각 등급마다 최소 3개(권장 30개 이상)는 있어야 학습할 수 있어요. 라벨을 더 달아 주세요.')

    k = int(min(5, cnt.min()))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    pred = {'logistic': np.zeros_like(y), 'lgbm': np.zeros_like(y)}
    for tr, te in skf.split(X, y):
        lr = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(),
                           LogisticRegression(max_iter=2000, class_weight='balanced'))
        lr.fit(X[tr], y[tr]); pred['logistic'][te] = lr.predict(X[te])
        m = lgb.LGBMClassifier(**LGB_PARAMS); m.fit(X[tr], y[tr]); pred['lgbm'][te] = m.predict(X[te])

    report = {'n': int(len(y)), 'class_counts': cnt.tolist(), 'folds': k, 'levels': LEVELS,
              'rule': scores(y, rules), 'logistic': scores(y, pred['logistic']), 'lgbm': scores(y, pred['lgbm'])}
    print(f'\n[{k}겹 교차검증]  macro F1 / 정확도 / 위험 재현율')
    for name in ('rule', 'logistic', 'lgbm'):
        s = report[name]
        print(f'  {name:9s} {s["macro_f1"]:.3f} / {s["accuracy"]:.3f} / {s["risk_recall"]:.3f}')
    print('\n[lgbm 혼동행렬] 행=정답, 열=예측 (정상, 주의, 위험)')
    for lv, row in zip(LEVELS, report['lgbm']['confusion']):
        print(f'  {lv}  {row}')

    # ---- 전체 데이터로 최종 학습 ----
    final = lgb.LGBMClassifier(**LGB_PARAMS); final.fit(X, y)
    gain = final.booster_.feature_importance(importance_type='gain')
    imp = sorted(zip(FEATURES, (gain / max(gain.sum(), 1e-9)).round(4).tolist()), key=lambda t: -t[1])
    report['importance'] = imp
    print('\n[특징 중요도 상위 8]')
    for n, v in imp[:8]:
        print(f'  {n:18s} {v:.3f}')

    ctx = dict(np.load(args.ctx, allow_pickle=False))
    bundle = dict(model=final, features=FEATURES, levels=LEVELS, version=f'risk-v1-n{len(y)}',
                  official_hashes=ctx['official_hashes'],
                  official_price=dict(zip(ctx['op_jan'].tolist(), ctx['op_val'].tolist())),
                  price_stats={j: tuple(v) for j, v in zip(ctx['ps_jan'].tolist(), ctx['ps_val'].tolist())},
                  goods_model_version=str(ctx['model_version']), cv=report)
    joblib.dump(bundle, args.out)
    json.dump(report, open('risk_report.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        top = imp[:12][::-1]
        plt.figure(figsize=(6, 4.5))
        plt.barh([t[0] for t in top], [t[1] for t in top], color='#f29bb1')
        plt.xlabel('gain share'); plt.title('Risk model feature importance'); plt.tight_layout()
        plt.savefig('risk_importance.png', dpi=150)
    except Exception as e:
        print('그래프 생략:', e)
    print(f'\n[save] {args.out}, risk_report.json, risk_importance.png')


if __name__ == '__main__':
    main()
