// Supabase 연결 정보
// Supabase 대시보드 > Project Settings > API 에서 복사해 넣으세요.
// anon key 는 브라우저에 공개돼도 되는 키예요 (권한은 schema.sql 의 RLS 정책으로 제한됨).
// 비워 두면 data/products.json 으로 동작하는 데모 모드가 됩니다.
globalThis.APP_CONFIG = {
  SUPABASE_URL: "https://fhlcnswhaiyhqtfctywo.supabase.co",
  SUPABASE_ANON_KEY: "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImZobGNuc3doYWl5aHF0ZmN0eXdvIiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTY0NjcxMjcsImV4cCI6MjExMjA0MzEyN30.tpfN7lwz3-jJqIU7rTGQPgwVZvAQavMnJ7iEPdmMD2A",
};
