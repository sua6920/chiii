import { renderMarket } from "./market.js";
/* 치이카와 굿즈 찾기 · 초판
 * 흐름: 사진 업로드 -> (Supabase Storage 저장) -> /api/classify 로 모델 호출 -> 후보 표시
 *       -> 상품 상세에서 정품 판매처 가격을 낮은 순으로 보여줌
 * 모델이 아직 연결되지 않았으면 전체 굿즈 목록에서 직접 고르게 안내한다.
 */
(() => {
  const cfg = window.APP_CONFIG || {};
  const sb = cfg.SUPABASE_URL && cfg.SUPABASE_ANON_KEY && window.supabase
    ? window.supabase.createClient(cfg.SUPABASE_URL, cfg.SUPABASE_ANON_KEY)
    : null;

  const $ = (s) => document.querySelector(s);
  const won = (n) => (n == null ? "가격 정보 없음" : n.toLocaleString("ko-KR") + "원");
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const uuid = () => (crypto.randomUUID ? crypto.randomUUID() : "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => { const r = (Math.random() * 16) | 0; return (c === "x" ? r : (r & 0x3) | 0x8).toString(16); }));

  const state = {
    products: [],
    byJan: new Map(),
    q: "", character: "", category: "", sort: "price", shown: 24,
    file: null, blob: null,
    searchId: null,
    pickMode: false,
    current: null,
    chatSession: 0,
  };

  function toast(msg, ms = 2600) {
    const t = $("#toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
  }

  // ---------------- 나의 관심 상품 (브라우저 localStorage) ----------------
  const LS_HIST = "cf_history_v1", LS_FAV = "cf_fav_v1";
  const lsGet = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };
  const lsSet = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } };
  const mine = { history: lsGet(LS_HIST, []), fav: lsGet(LS_FAV, []), tab: "history" };
  const saveHist = () => { while (!lsSet(LS_HIST, mine.history) && mine.history.length > 1) mine.history.pop(); };
  const saveFav = () => lsSet(LS_FAV, mine.fav);
  const isFav = (jan) => mine.fav.includes(jan);

  async function thumbDataURL(file, max = 200) {
    const bm = await createImageBitmap(file);
    const s = Math.min(1, max / Math.max(bm.width, bm.height));
    const c = document.createElement("canvas");
    c.width = Math.round(bm.width * s); c.height = Math.round(bm.height * s);
    c.getContext("2d").drawImage(bm, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.8);
  }

  function updateHist(id, patch) {
    const h = mine.history.find((x) => x.id === id);
    if (h) { Object.assign(h, patch); saveHist(); renderMine(); }
  }

  function fmtTime(t) {
    const d = new Date(t);
    return d.toLocaleDateString("ko-KR", { month: "long", day: "numeric" }) + " " + d.toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" });
  }

  function renderMine() {
    const nh = mine.history.length, nf = mine.fav.length;
    $("#cnt-history").textContent = nh ? nh : "";
    $("#cnt-fav").textContent = nf ? nf : "";
    const total = nh + nf;
    $("#mine-count").textContent = total; $("#mine-count").hidden = !total;
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.tab === mine.tab));
    $("#mine-history").hidden = mine.tab !== "history";
    $("#mine-fav").hidden = mine.tab !== "fav";

    if (!nh) {
      $("#mine-history").innerHTML = '<div class="empty">아직 사진으로 찾은 기록이 없어요. <a href="#find">사진 올려보기 →</a></div>';
    } else {
      $("#mine-history").innerHTML = mine.history.map((h) => {
        const p = h.chosen_jan && state.byJan.get(h.chosen_jan);
        const body = p
          ? `<div class="picked" data-jan="${esc(p.jan)}"><img src="${esc(p.image_url)}" alt="" referrerpolicy="no-referrer"><div><b>${esc(p.name_ko)}</b><div class="p">${p.min_price != null ? won(p.min_price) + " 부터" : ""}</div></div></div>`
          : (h.candidates && h.candidates.length
              ? `<div class="pending">AI 후보 ${h.candidates.length}개 · 아직 고르지 않았어요<a href="#" data-resume="${esc(h.id)}">이어서 고르기 →</a></div>`
              : `<div class="pending">아직 상품을 고르지 않았어요<a href="#" data-resume="${esc(h.id)}">목록에서 고르기 →</a></div>`);
        return `<div class="hist">
          <img class="photo" src="${esc(h.thumb || "")}" alt="올린 사진">
          <div><p class="when">${fmtTime(h.at)}</p>${body}</div>
          <button class="del" data-del="${esc(h.id)}" aria-label="기록 삭제">×</button>
        </div>`;
      }).join("") + '<div class="mine-actions"><button class="linkbtn" id="clear-hist">기록 전체 삭제</button></div>';
    }
    const favs = mine.fav.map((j) => state.byJan.get(j)).filter(Boolean);
    $("#mine-fav").innerHTML = favs.length
      ? favs.map((p) => cardHTML(p)).join("")
      : '<div class="empty" style="grid-column:1/-1">찜한 상품이 없어요. 상품 상세에서 ♡를 눌러 추가해 보세요.</div>';
  }

  function toggleFav(jan) {
    if (isFav(jan)) mine.fav = mine.fav.filter((j) => j !== jan);
    else mine.fav.unshift(jan);
    saveFav(); renderMine(); syncFavBtn(jan);
    toast(isFav(jan) ? "관심 상품에 추가했어요" : "관심 상품에서 뺐어요");
  }
  function syncFavBtn(jan) {
    const b = $("#d-fav"); const on = isFav(jan);
    b.classList.toggle("on", on);
    b.textContent = on ? "♥ 관심 상품에 담겨 있어요" : "♡ 관심 상품에 추가";
  }

  // ---------------- 데이터 ----------------
  async function loadProducts() {
    $("#grid").innerHTML = '<div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div>';
    let rows = [];
    try {
      if (sb) {
        const { data, error } = await sb.from("products").select("*, offers(*)").limit(2000);
        if (error) throw error;
        rows = data;
        $("#data-source").textContent = "데이터: Supabase (" + rows.length + "개 상품)";
      } else {
        rows = await (await fetch("data/products.json")).json();
        $("#data-source").textContent = "데모 모드: Supabase 연결 전이라 내장 데이터로 보여주고 있어요.";
      }
    } catch (e) {
      console.error(e);
      rows = await (await fetch("data/products.json")).json();
      $("#data-source").textContent = "Supabase 연결에 실패해 내장 데이터로 보여주고 있어요.";
    }
    // 예전 seed 로 들어간 잘못된 이미지 주소 보정 (cdn/shop/files/https://cdn.shopify.com/.../products/xxx)
    const fixUrl = (u) => String(u || "").replace(/^https:\/\/chiikawamarket\.jp\/cdn\/shop\/files\/https:\/\/cdn\.shopify\.com\/s\/files\/\d+\/\d+\/\d+\/\d+\/products\//, "https://chiikawamarket.jp/cdn/shop/products/");
    rows.forEach((p) => {
      p.image_url = fixUrl(p.image_url);
      p.images = (Array.isArray(p.images) ? p.images : []).map(fixUrl);
      p.offers = (p.offers || []).slice().sort((a, b) => a.price_krw - b.price_krw);
      p.min_price = p.offers.length ? p.offers[0].price_krw : null;
      p.jan = String(p.jan);
      state.byJan.set(p.jan, p);
    });
    state.products = rows;
    renderCatalog();
    renderMine();
  }

  // ---------------- 카드 ----------------
  function cardHTML(p, extra = {}) {
    const badge = extra.score != null
      ? `<span class="badge score">일치도 ${Math.round(extra.score * 100)}%</span>`
      : `<span class="badge ch-${esc(p.character)}">${esc(p.character)} · ${esc(p.category)}</span>`;
    const pre = (p.is_preorder ? '<span class="badge right">예약</span>' : "") + (isFav(p.jan) ? '<span class="heart">♥</span>' : "");
    return `<button class="card" data-jan="${esc(p.jan)}">
      <div class="thumb">${badge}${pre}<img loading="lazy" src="${esc(p.image_url)}" alt="${esc(p.name_ko)}" referrerpolicy="no-referrer" onerror="this.onerror=null;this.src='logo.svg';this.classList.add('noimg')"></div>
      <div class="body">
        <p class="name">${esc(p.name_ko)}</p>
        <p class="price">${p.min_price != null ? won(p.min_price) + "<small>부터</small>" : '<span class="muted">가격 정보 없음</span>'}</p>
      </div>
    </button>`;
  }

  function filtered() {
    const q = state.q.trim().toLowerCase();
    let list = state.products.filter((p) =>
      (!state.character || p.character === state.character) &&
      (!state.category || p.category === state.category) &&
      (!q || [p.name_ko, p.name_ja, p.jan].some((v) => (v || "").toLowerCase().includes(q)))
    );
    const s = state.sort;
    list.sort((a, b) =>
      s === "price" ? (a.min_price ?? 1e12) - (b.min_price ?? 1e12)
      : s === "new" ? String(b.released_on || "").localeCompare(String(a.released_on || ""))
      : a.name_ko.localeCompare(b.name_ko, "ko"));
    return list;
  }

  function renderCatalog() {
    const list = filtered();
    $("#catalog-count").textContent = `${list.length}개`;
    $("#grid").innerHTML = list.length
      ? list.slice(0, state.shown).map((p) => cardHTML(p)).join("")
      : '<p class="muted">검색 결과가 없어요. 다른 단어로 찾아보세요.</p>';
    $("#btn-more").hidden = list.length <= state.shown;
  }

  // ---------------- 상세 ----------------
  let priceRequest = 0;
  async function loadMarketPrices() {
    const p = state.current;
    if (!p) return;
    const request = ++priceRequest, box = $("#price-results"), button = $("#d-prices");
    button.disabled = true;
    box.textContent = "국내 상세페이지 및 메루카리 판매완료가 조회 중…";
    try {
      const response = await fetch("/api/prices?jan=" + encodeURIComponent(p.jan), {signal: AbortSignal.timeout(55000)});
      const data = await response.json();
      if (request !== priceRequest) return;
      if (!response.ok) throw new Error(data.error || "시세 조회 실패");
      renderMarket(box, p, data);
    } catch (err) {
      if (request === priceRequest) box.textContent = err.name === "TimeoutError" ? "조회 시간 초과. 다시 조회해 주세요." : (err.message || "시세 조회 실패");
    } finally {
      if (request === priceRequest) button.disabled = false;
    }
  }
  $("#d-prices").addEventListener("click", loadMarketPrices);
  function openDetail(jan) {
    const p = state.byJan.get(jan);
    if (!p) return;
    state.current = p;
    priceRequest++;
    $("#price-results").replaceChildren();
    $("#d-prices").disabled = false;
    state.chatSession++;
    $("#chat-messages").replaceChildren();
    $("#chat-question").value = "";
    $("#d-tag").textContent = `${p.character} · ${p.category}${p.is_preorder ? " · 예약상품" : ""}`;
    $("#d-name").textContent = p.name_ko;
    $("#d-name-ja").textContent = p.name_ja || "";
    $("#d-jan").textContent = "JAN " + p.jan;
    const imgs = (p.images && p.images.length ? p.images : [p.image_url]);
    $("#d-img").src = imgs[0];
    $("#d-img").alt = p.name_ko;
    $("#d-thumbs").innerHTML = imgs.map((u, i) => `<img src="${esc(u)}" data-i="${i}" class="${i ? "" : "on"}" referrerpolicy="no-referrer" alt="">`).join("");
    $("#d-offers").innerHTML = p.offers.length
      ? p.offers.map((o, i) => `<li class="offer ${i === 0 ? "best" : ""}">
          <span class="rank">${i + 1}</span>
          <div><div class="shop">${esc(o.shop)}${o.is_official ? " · 공식" : ""}</div>
            <div class="meta">${o.in_stock ? "구매 가능" : "품절 또는 예약 마감"}${o.note ? " · " + esc(o.note) : ""}</div></div>
          <div class="right"><div class="p">${won(o.price_krw)}</div>${o.url ? `<a href="${esc(o.url)}" target="_blank" rel="noopener">사러 가기 →</a>` : ""}</div>
        </li>`).join("")
      : '<li class="muted">아직 등록된 정품 판매처가 없어요.</li>';
    const kw = encodeURIComponent(("치이카와 " + p.name_ko.replace(/[()]/g, " ")).replace(/\s+/g, " ").trim());
    $("#d-ext").innerHTML = `
      <a href="https://kream.co.kr/search?keyword=${kw}" target="_blank" rel="noopener">KREAM에서 시세 보기</a>
      ${p.official_url ? `<a href="${esc(p.official_url)}" target="_blank" rel="noopener">공식몰 상품 페이지</a>` : ""}`;
    $("#d-pick").hidden = !state.pickMode;
    syncFavBtn(p.jan);
    if (!$("#detail").open) $("#detail").showModal();
    void loadMarketPrices();
  }

  // ---------------- 업로드 ----------------
  function setFile(f) {
    if (!f || !f.type.startsWith("image/")) return toast("이미지 파일만 올릴 수 있어요");
    state.file = f;
    const url = URL.createObjectURL(f);
    $("#preview").src = url; $("#preview").hidden = false;
    $("#drop-empty").hidden = true;
    $("#btn-find").disabled = false; $("#btn-reset").hidden = false;
  }

  function resetUpload() {
    state.file = null; state.searchId = null; state.pickMode = false;
    $("#file").value = ""; $("#preview").hidden = true; $("#drop-empty").hidden = false;
    $("#btn-find").disabled = true; $("#btn-reset").hidden = true;
    $("#result").hidden = true;
  }

  async function shrink(file, max = 1024) {
    const bm = await createImageBitmap(file);
    const s = Math.min(1, max / Math.max(bm.width, bm.height));
    const c = document.createElement("canvas");
    c.width = Math.round(bm.width * s); c.height = Math.round(bm.height * s);
    c.getContext("2d").drawImage(bm, 0, 0, c.width, c.height);
    return await new Promise((r) => c.toBlob(r, "image/jpeg", 0.9));
  }

  const blobToB64 = (b) => new Promise((r) => { const fr = new FileReader(); fr.onload = () => r(String(fr.result).split(",")[1]); fr.readAsDataURL(b); });

  // ---------------- 인식 대기 화면 ----------------
  const LOADING_IMGS = ["img/loading1.gif", "img/loading2.gif", "img/loading3.gif"];
  LOADING_IMGS.forEach((u) => { const i = new Image(); i.src = u; }); // 미리 불러두기
  const LOADING_MSGS = ["사진 속 상품을 살펴보는 중…", "비슷한 굿즈를 비교하는 중…", "정품 판매처 가격을 모으는 중…"];
  let loadingTimer = null;
  function showLoading() {
    $("#loading-img").src = LOADING_IMGS[Math.floor(Math.random() * LOADING_IMGS.length)];
    let k = 0; $("#loading-sub").textContent = LOADING_MSGS[0];
    loadingTimer = setInterval(() => { k = (k + 1) % LOADING_MSGS.length; $("#loading-sub").textContent = LOADING_MSGS[k]; }, 1400);
    $("#loading").hidden = false;
  }
  function hideLoading() { clearInterval(loadingTimer); $("#loading").hidden = true; }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  // 네트워크가 멈춰도 대기 화면이 끝없이 돌지 않게 시간 제한
  const withTimeout = (p, ms) => Promise.race([p, sleep(ms).then(() => ({ error: new Error("timeout") }))]);

  async function findGoods() {
    if (!state.file) return;
    const btn = $("#btn-find");
    btn.classList.add("loading"); btn.disabled = true;
    showLoading();
    const minWait = sleep(1800); // 너무 빨리 끝나도 대기 화면이 잠깐은 보이게
    try {
      const blob = await shrink(state.file);
      state.searchId = uuid();
      mine.history.unshift({ id: state.searchId, at: Date.now(), thumb: await thumbDataURL(state.file), candidates: [], chosen_jan: null });
      mine.history = mine.history.slice(0, 30);
      saveHist(); renderMine();
      let imagePath = null;
      if (sb) {
        imagePath = `${new Date().toISOString().slice(0, 10)}/${state.searchId}.jpg`;
        const up = await withTimeout(sb.storage.from("uploads").upload(imagePath, blob, { contentType: "image/jpeg" }), 15000);
        if (up.error) { console.warn(up.error); imagePath = null; }
        const ins = await withTimeout(sb.from("searches").insert({ id: state.searchId, image_path: imagePath }), 8000);
        if (ins.error) console.warn(ins.error);
      }
      let res = { ready: false };
      try {
        const body = imagePath ? { search_id: state.searchId, image_path: imagePath }
                               : { search_id: state.searchId, image_base64: await blobToB64(blob) };
        const r = await fetch("/api/classify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: AbortSignal.timeout(45000) });
        if (r.ok) res = await r.json();
      } catch (e) { console.warn("classify 호출 실패", e); }
      await minWait;
      hideLoading();
      showResult(res);
    } finally {
      hideLoading();
      btn.classList.remove("loading"); btn.disabled = false;
    }
  }

  function showResult(res) {
    $("#result").hidden = false;
    state.pickMode = true;
    const cands = (res.candidates || []).map((c) => ({ p: state.byJan.get(String(c.jan)), score: Number(c.score) })).filter((c) => c.p && Number.isFinite(c.score)).sort((a,b)=>b.score-a.score);
    if (state.searchId) updateHist(state.searchId, { candidates: cands.map((c) => ({ jan: c.p.jan, score: c.score })) });
    if (res.ready && cands.length) {
      const top = cands[0];
      $("#result-sub").textContent = "최고 일치 후보: " + top.p.name_ko + " · JAN " + top.p.jan + " · 모델 점수 " + (100*top.score).toFixed(1) + "%. 자동으로 시세를 조회합니다. 다른 상품이면 아래 후보를 선택하세요.";
      $("#candidates").innerHTML = cands.slice(0, 3).map((c) => cardHTML(c.p, { score: c.score })).join("");
      // 자동 선택은 사용자 검증 라벨이 아니다. 기존 확인 버튼으로만 피드백 저장.
      openDetail(top.p.jan);
    } else {
      $("#result-sub").textContent = "";
      $("#candidates").innerHTML = `<div class="notice" style="grid-column:1/-1">
        <b>AI 상품 인식 결과를 가져오지 못했어요.</b> ${esc(res.reason || "")}
        아래 전체 굿즈에서 같은 상품을 골라주시면 정품 최저가를 보여드릴게요. 고른 결과는 인식 모델을 학습하는 데 쓰여요.
      </div>`;
      setTimeout(() => $("#catalog").scrollIntoView({ behavior: "smooth" }), 400);
    }
    if (!$("#detail").open) $("#result").scrollIntoView({ behavior: "smooth" });
  }

  async function pickCurrent() {
    const p = state.current;
    if (!p) return;
    if (sb && state.searchId) {
      const { error } = await sb.from("feedback").insert({ search_id: state.searchId, chosen_jan: p.jan });
      if (error) console.warn(error);
    }
    if (state.searchId) updateHist(state.searchId, { chosen_jan: p.jan });
    toast("기록에 저장했어요! 모델 학습에도 쓸게요");
    $("#d-pick").hidden = true;
  }

  // ---------------- 이벤트 ----------------
  $("#file").addEventListener("change", (e) => setFile(e.target.files[0]));
  const dz = $("#dropzone");
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
  $("#btn-find").addEventListener("click", findGoods);
  $("#btn-reset").addEventListener("click", resetUpload);

  $("#q").addEventListener("input", (e) => { state.q = e.target.value; state.shown = 24; renderCatalog(); });
  $("#sort").addEventListener("change", (e) => { state.sort = e.target.value; renderCatalog(); });
  $("#chips-category").addEventListener("click", (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    document.querySelectorAll("#chips-category .chip").forEach((c) => c.classList.toggle("on", c === b));
    state.category = b.dataset.v; state.shown = 24; renderCatalog();
  });
  $("#chips-character").addEventListener("click", (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    document.querySelectorAll("#chips-character .chip").forEach((c) => c.classList.toggle("on", c === b));
    state.character = b.dataset.v; state.shown = 24; renderCatalog();
  });
  $("#btn-more").addEventListener("click", () => { state.shown += 24; renderCatalog(); });

  document.addEventListener("click", (e) => {
    const card = e.target.closest(".card");
    if (card) openDetail(card.dataset.jan);
    const th = e.target.closest("#d-thumbs img");
    if (th) {
      $("#d-img").src = th.src;
      document.querySelectorAll("#d-thumbs img").forEach((i) => i.classList.toggle("on", i === th));
    }
  });
  $("#detail-close").addEventListener("click", () => $("#detail").close());
  $("#detail").addEventListener("click", (e) => { if (e.target.id === "detail") $("#detail").close(); });
  $("#d-pick").addEventListener("click", pickCurrent);
  $("#d-fav").addEventListener("click", () => state.current && toggleFav(state.current.jan));
  $("#chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("#chat-question"), button = $("#chat-send");
    const question = input.value.trim(), jan = state.current?.jan, session = state.chatSession;
    if (!question || !jan || button.disabled) return;
    const addMessage = (text, kind) => {
      const item = document.createElement("p");
      item.className = "chat-message " + kind;
      item.textContent = text;
      $("#chat-messages").append(item);
    };
    addMessage(question, "chat-user");
    input.value = ""; button.disabled = true; button.textContent = "답변 중…";
    try {
      const response = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ jan, question }), signal: AbortSignal.timeout(30000) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "답변을 불러오지 못했어요.");
      if (state.chatSession === session && $("#detail").open) {
        addMessage(data.answer, "chat-assistant");
        const matches = Array.isArray(data.alternatives) ? data.alternatives.filter(p => state.byJan.has(p.jan)).slice(0, 3) : [];
        if (matches.length) {
          const container = document.createElement("div");
          container.className = "chat-recommendations";
          for (const match of matches) {
            const item = document.createElement("button");
            item.type = "button"; item.className = "chat-recommendation";
            item.textContent = match.name + (match.price_krw == null ? "" : " · " + won(match.price_krw) + "부터");
            item.addEventListener("click", () => openDetail(match.jan));
            container.append(item);
          }
          $("#chat-messages").append(container);
        }
      }
    } catch (err) {
      if (state.chatSession === session && $("#detail").open) addMessage(err.name === "TimeoutError" ? "응답 시간이 초과됐어요. 다시 시도해 주세요." : (err.message || "연결하지 못했어요. 다시 시도해 주세요."), "chat-error");
    } finally { button.disabled = false; button.textContent = "보내기"; }
  });
  document.querySelector(".tabs").addEventListener("click", (e) => {
    const t = e.target.closest(".tab"); if (!t) return;
    mine.tab = t.dataset.tab; renderMine();
  });
  $("#mine").addEventListener("click", (e) => {
    const del = e.target.closest("[data-del]");
    if (del) { mine.history = mine.history.filter((h) => h.id !== del.dataset.del); saveHist(); renderMine(); return; }
    if (e.target.id === "clear-hist") { if (confirm("사진 검색 기록을 모두 지울까요?")) { mine.history = []; saveHist(); renderMine(); } return; }
    const resume = e.target.closest("[data-resume]");
    if (resume) {
      e.preventDefault();
      const h = mine.history.find((x) => x.id === resume.dataset.resume);
      if (!h) return;
      state.searchId = h.id; state.pickMode = true;
      if (h.candidates && h.candidates.length) {
        $("#result").hidden = false;
        $("#result-sub").textContent = "맞는 상품을 눌러 정품 최저가를 확인하세요.";
        $("#candidates").innerHTML = h.candidates.map((c) => state.byJan.get(c.jan)).filter(Boolean).map((p, i) => cardHTML(p, { score: h.candidates[i].score })).join("");
        $("#result").scrollIntoView({ behavior: "smooth" });
      } else {
        toast("같은 상품을 고르고 '네, 이 상품이 맞아요'를 눌러주세요");
        $("#catalog").scrollIntoView({ behavior: "smooth" });
      }
      return;
    }
    const picked = e.target.closest(".picked");
    if (picked) openDetail(picked.dataset.jan);
  });

  loadProducts();
})();
