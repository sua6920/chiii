-- 치이카와 굿즈 찾기 · Supabase 스키마
-- Supabase 대시보드 > SQL Editor 에서 이 파일 전체를 실행한 뒤 seed.sql 을 실행하세요.

-- 1) 상품 (굿즈 카탈로그)
create table if not exists products (
  id           bigserial primary key,
  jan          text unique not null,          -- JAN 바코드 번호. 판매처끼리 같은 상품을 맞추는 키
  character    text not null,                 -- 우사기, 치이카와, 하치와레 ...
  category     text not null,                 -- 마스코트 / 인형
  name_ko      text not null,
  name_ja      text,
  image_url    text,
  images       jsonb default '[]'::jsonb,
  official_url text,
  released_on  date,
  is_preorder  boolean default false,
  created_at   timestamptz default now()
);

-- 2) 판매처별 가격 (정품 판매처만)
create table if not exists offers (
  id          bigserial primary key,
  product_id  bigint references products(id) on delete cascade,
  shop        text not null,                  -- 일본 치이카와 마켓, KREAM ...
  price_krw   integer not null,
  url         text,
  in_stock    boolean default true,
  is_official boolean default false,
  note        text,
  updated_at  timestamptz default now()
);
create index if not exists offers_product_idx on offers(product_id, price_krw);

-- 3) 사진 검색 기록 (나중에 모델 재학습 데이터로도 쓸 수 있음)
create table if not exists searches (
  id            uuid primary key default gen_random_uuid(),
  created_at    timestamptz default now(),
  image_path    text,                         -- storage 'uploads' 버킷 안 경로
  model_version text,
  candidates    jsonb,                        -- [{jan, score}, ...]
  chosen_jan    text                          -- (예비) 최종 선택 상품
);

-- 3-1) 사용자가 후보 중 고른 상품 (모델 정답 라벨로 활용)
create table if not exists feedback (
  id          bigserial primary key,
  search_id   uuid references searches(id) on delete cascade,
  chosen_jan  text not null,
  created_at  timestamptz default now()
);

-- 4) 상품별 최저가 뷰
create or replace view product_cards with (security_invoker = true) as
select p.*,
       (select min(o.price_krw) from offers o where o.product_id = p.id) as min_price,
       (select count(*) from offers o where o.product_id = p.id) as offer_count
from products p;

-- 5) 보안 정책 (RLS): 상품·가격은 누구나 읽기만, 검색 기록은 누구나 추가만
alter table products enable row level security;
alter table offers   enable row level security;
alter table searches enable row level security;
alter table feedback enable row level security;

drop policy if exists "read products" on products;
create policy "read products" on products for select using (true);
drop policy if exists "read offers" on offers;
create policy "read offers" on offers for select using (true);
drop policy if exists "insert searches" on searches;
create policy "insert searches" on searches for insert with check (true);
drop policy if exists "insert feedback" on feedback;
create policy "insert feedback" on feedback for insert with check (true);

-- 6) 업로드 사진 저장소 (비공개 버킷, 업로드만 허용)
insert into storage.buckets (id, name, public)
values ('uploads', 'uploads', false)
on conflict (id) do nothing;

drop policy if exists "anon upload" on storage.objects;
create policy "anon upload" on storage.objects
  for insert to anon, authenticated
  with check (bucket_id = 'uploads');

-- 7) 권한 부여 (새 Supabase 프로젝트는 SQL로 만든 테이블에 anon 권한이 자동으로 안 붙는다)
grant usage on schema public to anon, authenticated;
grant select on products, offers, product_cards to anon, authenticated;
grant insert on searches, feedback to anon, authenticated;
grant usage, select on sequence feedback_id_seq to anon, authenticated;

-- (2026-12-05 수정) 예전 seed.sql 을 이미 실행했다면 아래 한 줄로 깨진 이미지 주소를 고칠 수 있다.
-- update products set image_url = replace(image_url, 'https://chiikawamarket.jp/cdn/shop/files/https://cdn.shopify.com/s/files/1/0626/7142/1681/products/', 'https://chiikawamarket.jp/cdn/shop/products/'), images = replace(images::text, 'https://chiikawamarket.jp/cdn/shop/files/https://cdn.shopify.com/s/files/1/0626/7142/1681/products/', 'https://chiikawamarket.jp/cdn/shop/products/')::jsonb;
