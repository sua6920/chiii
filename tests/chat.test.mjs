import test from 'node:test';
import assert from 'node:assert/strict';
import handler from '../api/chat.js';

globalThis.APP_CONFIG = {};

const run = async (method, body) => {
  const res = { statusCode: 200, setHeader() {}, status(n) { this.statusCode = n; return this; }, json(data) { this.data = data; return this; } };
  await handler({ method, body }, res);
  return res;
};

test('validates method, input, and unknown product', async () => {
  process.env.GEMINI_API_KEY = 'test-key';
  assert.equal((await run('GET', {})).statusCode, 405);
  assert.equal((await run('POST', { jan: 'x', question: '질문' })).statusCode, 400);
  assert.equal((await run('POST', { jan: '12345678', question: '질문' })).statusCode, 404);
});

test('returns catalog price and link separately from generated answer', async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async () => new Response(JSON.stringify({ candidates: [{ content: { parts: [{ text: '테스트 응답' }] } }] }), { status: 200 });
  try {
    const res = await run('POST', { jan: '4571609408697', question: '가격은?' });
    assert.equal(res.statusCode, 200);
    assert.equal(res.data.answer, '테스트 응답');
    assert.equal(res.data.offers[0].price_krw, 19200);
    assert.match(res.data.offers[0].url, /^https:\/\//);
    assert.equal(res.data.source, 'demo');
  } finally { globalThis.fetch = original; }
});

test('recommends catalog alternatives for a subjective request', async () => {
  const original = globalThis.fetch;
  let prompt = '';
  globalThis.fetch = async (_url, options) => {
    prompt = JSON.parse(options.body).contents[0].parts[0].text;
    return new Response(JSON.stringify({ candidates: [{ content: { parts: [{ text: '이 상품들도 살펴보세요.' }] } }] }), { status: 200 });
  };
  try {
    const res = await run('POST', { jan: '4571609408697', question: '얘보다 더 귀여운 거 없어?' });
    assert.equal(res.statusCode, 200);
    assert.equal(res.data.alternatives.length, 3);
    assert.ok(res.data.alternatives.every(p => p.character === '치이카와' && p.jan !== '4571609408697'));
    assert.match(prompt, /alternatives/);
    const explicit = await run('POST', { jan: '4571609408697', question: '우사기 다른 상품 추천해줘' });
    assert.ok(explicit.data.alternatives.length > 0);
    assert.ok(explicit.data.alternatives.every(p => p.character === '우사기'));
  } finally { globalThis.fetch = original; }
});

test('logs only stage and upstream status on catalog failure', async () => {
  const originalFetch = globalThis.fetch;
  const originalError = console.error;
  const logs = [];
  globalThis.APP_CONFIG = { SUPABASE_URL: 'https://example.test', SUPABASE_ANON_KEY: 'private-test-key' };
  globalThis.fetch = async () => new Response('', {status: 401});
  console.error = (...args) => logs.push(args.join(' '));
  try {
    const res = await run('POST', { jan: '4571609408697', question: '가격?' });
    assert.equal(res.statusCode, 503);
    assert.ok(logs.some(line => line.includes('product_lookup') && line.includes('401')));
    assert.ok(logs.every(line => !line.includes('private-test-key') && !line.includes('가격?')));
  } finally {
    globalThis.fetch = originalFetch; console.error = originalError;
    globalThis.APP_CONFIG = {};
  }
});
