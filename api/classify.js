// Vercel 서버리스 함수: POST /api/classify
// 요청: { search_id, image_path }   (Supabase Storage 'uploads' 버킷 안 경로)
//   또는 { search_id, image_base64 } (Supabase 미연결 데모 모드)
// 응답: { ready: true, model_version, candidates: [{ jan, score }, ...] }
//   모델이 아직 없으면 { ready: false }
//
// 나중에 모델 서버를 만들면 Vercel 환경변수에 MODEL_ENDPOINT 를 넣기만 하면 연결된다.
// 모델 서버는 POST { image_url } 또는 { image_base64 } 를 받아 { candidates: [{jan, score}], model_version } 을 돌려주면 된다.
//
// 필요한 Vercel 환경변수 (Settings > Environment Variables)
//   SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY : 업로드 사진의 임시 URL 발급 + 검색 기록 저장용 (서버에서만 사용)
//   MODEL_ENDPOINT (선택), MODEL_API_KEY (선택)

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "POST only" });
  const { search_id, image_path, image_base64 } = req.body || {};
  const { SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, MODEL_ENDPOINT, MODEL_API_KEY } = process.env;

  if (!MODEL_ENDPOINT) return res.status(200).json({ ready: false, reason: "MODEL_ENDPOINT not set" });

  try {
    // 1) 모델에 보낼 이미지 준비
    let payload;
    if (image_path && SUPABASE_URL && SUPABASE_SERVICE_ROLE_KEY) {
      const r = await fetch(`${SUPABASE_URL}/storage/v1/object/sign/uploads/${image_path}`, {
        method: "POST",
        headers: { Authorization: `Bearer ${SUPABASE_SERVICE_ROLE_KEY}`, apikey: SUPABASE_SERVICE_ROLE_KEY, "Content-Type": "application/json" },
        body: JSON.stringify({ expiresIn: 300 }),
        signal: AbortSignal.timeout(10000),
      });
      const j = await r.json();
      if (!j.signedURL) throw new Error("signed url 발급 실패");
      payload = { image_url: `${SUPABASE_URL}/storage/v1${j.signedURL}` };
    } else if (image_base64) {
      payload = { image_base64 };
    } else {
      return res.status(400).json({ error: "image_path 또는 image_base64 필요" });
    }

    // 2) 모델 호출
    const m = await fetch(MODEL_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json", "ngrok-skip-browser-warning": "1", ...(MODEL_API_KEY ? { Authorization: `Bearer ${MODEL_API_KEY}` } : {}) },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(30000),   // 모델 서버(노트북)가 꺼져 있거나 잠들면 30초 뒤 포기
    });
    if (!m.ok) throw new Error("model " + m.status);
    const out = await m.json();
    const candidates = (out.candidates || []).slice(0, 5);

    // 3) 검색 기록에 결과 저장
    if (search_id && SUPABASE_URL && SUPABASE_SERVICE_ROLE_KEY) {
      await fetch(`${SUPABASE_URL}/rest/v1/searches?id=eq.${encodeURIComponent(search_id)}`, {
        method: "PATCH",
        headers: { Authorization: `Bearer ${SUPABASE_SERVICE_ROLE_KEY}`, apikey: SUPABASE_SERVICE_ROLE_KEY, "Content-Type": "application/json", Prefer: "return=minimal" },
        body: JSON.stringify({ candidates, model_version: out.model_version || null }),
      }).catch(() => {});
    }
    return res.status(200).json({ ready: true, model_version: out.model_version || null, candidates });
  } catch (e) {
    console.error(e);
    return res.status(200).json({ ready: false, reason: String(e.message || e) });
  }
}
