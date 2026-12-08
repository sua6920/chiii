const esc = s => String(s ?? "").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const won = n => Number(n).toLocaleString("ko-KR")+"원";
const valid = n => Number.isFinite(n) && n>0;
function safeURL(s) { try { const u=new URL(s); return u.protocol==="https:" ? u.href : null; } catch {return null;} }
export function distribution(prices,selected) {
  const xs=prices.filter(valid).sort((a,b)=>a-b);
  if(!xs.length)return [];
  const width=Math.max(1000,Math.ceil((xs.at(-1)-xs[0])/8000)*1000);
  const bins=new Map();
  for(const p of xs){const low=Math.floor(p/width)*width;bins.set(low,(bins.get(low)||0)+1);}
  return [...bins].map(([low,count])=>({low,high:low+width,count,selected:selected>=low&&selected<low+width}));
}
export function analyzeOffer(offer,offers,sold,rate) {
  const others=offers.filter(x=>x!==offer && valid(x.price));
  const rank=others.length ? Math.round(100*others.reduce((s,x)=>s+(x.price<offer.price?1:x.price===offer.price ? 0.5 : 0),0)/others.length):null;
  const refs=sold.filter(x=>valid(x.price)&& (offer.condition==="new" ? (x.conditionType==="new"||x.used===false&&x.conditionType==null) : offer.condition==="used" ? (x.conditionType==="used"||x.used===true&&x.conditionType==null):false)).map(x=>x.price).sort((a,b)=>a-b);
  const n=refs.length, medianJPY=n?(refs[Math.floor(n/2)]+refs[Math.floor((n-1)/2)])/2:null;
  const medianKRW=medianJPY!==null&&valid(rate)?Math.round(medianJPY*rate):null;
  const ratio=medianKRW&&valid(offer.price)?offer.price/(medianJPY*rate):null;
  let label="판단 보류",message="동일 상태의 판매완료 표본 5건 이상과 환율이 필요합니다.";
  if(n>=5&&ratio!==null){
    if(ratio<=.5){label="저가 주의 높음";message="가격이 일본 판매완료 중앙값보다 지나치게 낮아요. 가품 가능성을 포함해 실물 사진, 택과 판매자 이력을 확인하세요.";}
    else if(ratio<=.7){label="저가 주의";message="일본 판매완료 중앙값 대비 가격이 낮아요. 제품 상태와 정품 근거를 확인하세요.";}
    else{label="저가 경고 기준 이상";message="가격 기준의 저가 경고는 없지만 정품이라는 의미는 아닙니다.";}
  }
  return {rank,domesticCount:others.length,referenceCount:n,medianJPY,medianKRW,ratio,label,message};
}
export function renderMarket(box,p,data){
  const sold=(data.sold||[]).filter(x=>safeURL(x.url)&&valid(x.price));
  const offers=(data.offers||[]).filter(x=>safeURL(x.url)&&valid(x.price)).sort((a,b)=>a.price-b.price);
  const status=data.status||{};
  const jpURL="https://jp.mercari.com/search?keyword="+encodeURIComponent(p.name_ja)+"&status=sold_out";
  const statusText=(key,rows,env)=>status[key]==="missing_key"?env+" 설정 필요":status[key]==="failed"||data[key]===null?"조회 실패":status[key]==="partial"?"일부 검색 또는 페이지 범위 제한 · "+rows.length+"건":rows.length+"건 확인";
  box.innerHTML='<p class="muted small">공식 상품명 기준 · JAN '+esc(p.jan)+' · '+esc(data.asOf||"")+'</p><h4>일본 메루카리 판매완료 시세</h4><p>'+esc(statusText("sold",sold,"SEARCHAPI_KEY"))+' · <a target="_blank" rel="noopener noreferrer" href="'+esc(jpURL)+'">메루카리 판매완료 검색 열기</a></p>';
  if(sold.length)box.insertAdjacentHTML("beforeend",'<details><summary>거래 근거 '+sold.length+'건 보기 (엔)</summary><ul class="market-links">'+sold.map(x=>'<li><a target="_blank" rel="noopener noreferrer" href="'+esc(safeURL(x.url))+'">'+esc(x.title||"판매완료 매물")+'</a> · ¥'+x.price.toLocaleString("ja-JP")+' · '+esc(x.condition||"상태 미확인")+'</li>').join("")+'</ul></details>');
  box.insertAdjacentHTML("beforeend",'<h4>국내 판매 상세페이지 리스트 ('+offers.length+'건)</h4><p class="muted small">검색 범위에서 확인한 매물 전체 · 배송비 제외 · 링크 선택 시 가격 분석 표시</p><p>'+esc(statusText("offers",offers,"FIRECRAWL_API_KEY"))+'</p>');
  if(!offers.length){box.append("가격과 동일 상품 여부가 확인된 매물이 없거나 조회하지 못했습니다.");return;}
  const list=document.createElement("ol"),chart=document.createElement("section"),detail=document.createElement("section"),links=[];
  list.className="market-links";chart.className="market-chart";detail.className="market-analysis";
  function select(i){
    const o=offers[i];links.forEach((a,j)=>{a.classList.toggle("market-selected",i===j);if(i===j)a.setAttribute("aria-current","true");else a.removeAttribute("aria-current");});
    const bins=distribution(offers.map(x=>x.price),o.price),max=Math.max(1,...bins.map(b=>b.count));
    chart.innerHTML='<h4>국내 판매호가 분포 ('+offers.length+'건)</h4><p>선택 가격: <strong>'+won(o.price)+'</strong></p><table class="market-distribution"><thead><tr><th>가격 구간</th><th>매물 수</th><th>선택</th></tr></thead><tbody>'+bins.map(b=>'<tr class="'+(b.selected?"market-selected":"")+'"><th>'+won(b.low)+' ~ '+won(b.high-1)+'</th><td><span class="market-bar" style="width:'+Math.round(100*b.count/max)+'%"></span>'+b.count+'건</td><td>'+(b.selected?"◀ "+won(o.price):"")+'</td></tr>').join("")+'</tbody></table>';
    const a=analyzeOffer(o,offers,sold,data.rate);
    detail.innerHTML='<h4>선택한 매물의 가격 분석</h4><p><strong>'+esc(o.title)+'</strong> · '+won(o.price)+'</p><p>국내 가격 위치: '+(a.rank===null?"비교 매물 없음":a.rank+"백분위 (다른 매물 "+a.domesticCount+"건)")+'</p><p>메루카리 동일 상태 표본 '+a.referenceCount+'건'+(a.medianJPY===null?"":" · 중앙값 ¥"+a.medianJPY.toLocaleString("ja-JP"))+(a.medianKRW===null?"":" (약 "+won(a.medianKRW)+", 환율 "+esc(data.date||"날짜 미확인")+")")+'</p><p>'+(a.ratio===null?"":"일본 중앙값의 "+(100*a.ratio).toFixed(1)+"% · ")+'<strong>'+esc(a.label)+'</strong></p><p>'+esc(a.message)+'</p><p class="muted small">가격만으로 가품을 확정할 수 없습니다. 배송비 포함 여부, 수입비용, 상태 및 할인에 따라 차이가 날 수 있습니다.</p><a class="btn ghost" target="_blank" rel="noopener noreferrer" href="'+esc(safeURL(o.url))+'">선택한 판매 상세페이지 열기 ↗</a>';
  }
  offers.forEach((o,i)=>{const li=document.createElement("li"),a=document.createElement("a");a.href=safeURL(o.url);a.target="_blank";a.rel="noopener noreferrer";a.textContent=o.shop+" · "+o.title+" · "+won(o.price)+" · "+({new:"새상품",used:"중고",unknown:"상태 미확인"}[o.condition]||"상태 미확인");a.addEventListener("click",e=>{if(!e.ctrlKey&&!e.metaKey&&!e.shiftKey&&!e.altKey){e.preventDefault();select(i);}});links.push(a);li.append(a);list.append(li);});
  box.append(list,chart,detail);select(0);
}
