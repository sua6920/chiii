"""
2단계. 라벨링 페이지 만들기

  python make_label_page.py --n 400

risk_features.csv 에서 매물 N개를 뽑아 label.html 을 만든다.
위험한 매물은 드물어서 무작위로 뽑으면 거의 다 '정상'이 된다.
그래서 규칙 점수(rule) 기준으로 정상/주의/위험 후보를 비슷한 비율로 섞어 뽑는다.

label.html 을 브라우저로 열고 (model 폴더 안에서, 사진 경로가 상대경로라서)
  1 = 정상, 2 = 주의, 3 = 위험, 0 = 건너뛰기(판단 불가), ← → = 이동
다 끝나면 [labels.csv 저장] 을 눌러 model 폴더에 넣는다.
라벨은 브라우저에 자동 저장돼서 중간에 닫았다가 이어서 해도 된다.
"""
import argparse, csv, html, json, os, random

GUIDE = """<b>라벨 기준</b> (확실한 가품인지가 아니라 <u>거래 전에 확인이 필요한지</u>로 판단)<br>
<b>정상</b> 실물 사진, 가격이 시세 범위, 이상한 표현 없음<br>
<b>주의</b> 공식 사진만 있음, 정가보다 꽤 쌈(50~70%), 정품 여부 모름, 같은 새상품 여러 개, 사진과 제목이 조금 안 맞음 중 1~2개<br>
<b>위험</b> 정가의 절반 이하인데 새상품 다량, 중국·비공식 표현, 사진 속 물건이 공식 사진과 생김새가 다름(얼굴, 색, 비율), 신호 여러 개가 겹침"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='risk_features.csv')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--cache', default='bj_cache')
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='label.html')
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.features, encoding='utf-8-sig')))
    random.seed(args.seed)
    by = {0: [], 1: [], 2: []}
    for r in rows:
        by[int(r['rule'])].append(r)
    for v in by.values():
        random.shuffle(v)
    want = {2: args.n // 4, 1: args.n * 3 // 8}
    pick = by[2][:want[2]] + by[1][:want[1]]
    pick += by[0][:args.n - len(pick)]
    random.shuffle(pick)        # 규칙 순서대로 보면 라벨이 따라가니까 섞는다

    items = []
    for r in pick:
        photos = [f"{args.cache}/{r['pid']}_{n}.jpg" for n in range(1, 6) if os.path.exists(os.path.join(args.cache, f"{r['pid']}_{n}.jpg"))]
        off = f"{args.data}/{r['jan']}/0.jpg"
        op = r['official_price']
        ratio = f"{round(float(r['price']) / float(op) * 100)}%" if op and r['price'] and float(r['price']) > 0 else '-'
        items.append(dict(pid=r['pid'], title=r['title'], price=r['price'], official=op, ratio=ratio, name=r['name'],
                          jan=r['jan'], photos=photos, off=off, rule=int(r['rule']),
                          match=r['match_cos'], reuse=r['reuse_count'],
                          url=f"https://m.bunjang.co.kr/products/{r['pid']}"))

    page = TEMPLATE.replace('__DATA__', json.dumps(items, ensure_ascii=False)).replace('__GUIDE__', GUIDE)
    open(args.out, 'w', encoding='utf-8').write(page)
    print(f'[label] {len(items)}개 매물 -> {args.out}  (규칙 후보 위험 {min(want[2], len(by[2]))}, 주의 {min(want[1], len(by[1]))})')


TEMPLATE = r"""<!doctype html><meta charset="utf-8"><title>위험도 라벨링</title>
<style>
body{font-family:-apple-system,'Apple SD Gothic Neo',sans-serif;margin:0;background:#faf7f2;color:#333}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #eee;padding:10px 20px;display:flex;gap:14px;align-items:center;z-index:2}
.bar{flex:1;height:8px;background:#eee;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:#f29bb1}
button{border:0;border-radius:8px;padding:8px 14px;font-size:14px;cursor:pointer;background:#eee}
.guide{font-size:13px;line-height:1.6;background:#fff;margin:14px 20px;padding:12px 16px;border-radius:10px}
.card{background:#fff;margin:14px 20px;padding:16px;border-radius:12px;box-shadow:0 1px 4px #0001}
.photos{display:flex;gap:8px;overflow-x:auto}.photos img{height:220px;border-radius:8px}
.photos img.off{outline:3px solid #f29bb1}
.meta{margin:10px 0;font-size:14px;line-height:1.7}.meta b{font-size:16px}
.btns button{font-size:16px;padding:10px 22px;margin-right:8px}
.b0.on{background:#8fd19e}.b1.on{background:#f5d76e}.b2.on{background:#f08a8a}.bs.on{background:#bbb}
.hint{color:#999;font-size:12px;display:none}.showhint .hint{display:inline}
</style>
<header><b>위험도 라벨링</b><div class="bar"><i id="prog"></i></div><span id="cnt"></span>
<label><input type="checkbox" id="hint"> 규칙 힌트</label>
<button id="imp">불러오기</button><input type="file" id="file" accept=".csv" hidden>
<button id="exp" style="background:#f29bb1;color:#fff">labels.csv 저장</button></header>
<div class="guide">__GUIDE__<br>단축키 <b>1</b> 정상 <b>2</b> 주의 <b>3</b> 위험 <b>0</b> 건너뛰기 <b>← →</b> 이동. 분홍 테두리가 공식 사진.</div>
<div id="card" class="card"></div>
<script>
const D=__DATA__, KEY='cf_risk_labels_v1', NAMES=['정상','주의','위험'];
let L={}; try{L=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
let i=D.findIndex(d=>!(d.pid in L)); if(i<0)i=0;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function save(){try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){}}
function render(){
  const d=D[i], v=L[d.pid];
  card.innerHTML=`<div class="photos"><img class="off" src="${esc(d.off)}" title="공식 사진">${d.photos.map(p=>`<img src="${esc(p)}">`).join('')}</div>
  <div class="meta"><b>${esc(d.title)}</b><br>
  매물가 <b>${Number(d.price).toLocaleString()}원</b> · 공식가 ${d.official?Number(d.official).toLocaleString()+'원':'-'} · 비율 <b>${d.ratio}</b><br>
  모델 매칭 ${esc(d.name)} (유사도 ${esc(d.match)}) · 공식 사진 재사용 ${esc(d.reuse)}장
  <span class="hint"> · 규칙 힌트 ${NAMES[d.rule]}</span><br>
  <a href="${esc(d.url)}" target="_blank">번개장터에서 보기</a> · ${i+1} / ${D.length}</div>
  <div class="btns"><button class="b0 ${v===0?'on':''}" onclick="lab(0)">1 정상</button><button class="b1 ${v===1?'on':''}" onclick="lab(1)">2 주의</button>
  <button class="b2 ${v===2?'on':''}" onclick="lab(2)">3 위험</button><button class="bs ${v===-1?'on':''}" onclick="lab(-1)">0 건너뛰기</button></div>`;
  const n=Object.keys(L).filter(k=>D.some(d=>d.pid==k)).length;
  cnt.textContent=`${n} / ${D.length}`; prog.style.width=(n/D.length*100)+'%';
}
function lab(v){L[D[i].pid]=v; save(); if(i<D.length-1)i++; render();}
document.onkeydown=e=>{if(e.key==='1')lab(0);else if(e.key==='2')lab(1);else if(e.key==='3')lab(2);else if(e.key==='0')lab(-1);
  else if(e.key==='ArrowRight'&&i<D.length-1){i++;render()}else if(e.key==='ArrowLeft'&&i>0){i--;render()}};
hint.onchange=()=>document.body.classList.toggle('showhint',hint.checked);
exp.onclick=()=>{const rows=['pid,label',...Object.entries(L).filter(([k,v])=>v>=0).map(([k,v])=>`${k},${v}`)];
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));a.download='labels.csv';a.click();};
imp.onclick=()=>file.click();
file.onchange=async()=>{const t=await file.files[0].text();t.split(/\r?\n/).slice(1).forEach(l=>{const [k,v]=l.split(',');if(k)L[k]=+v});save();render();};
render();
</script>"""

if __name__ == '__main__':
    main()
