import test from "node:test";
import assert from "node:assert/strict";
import { analyzeOffer, distribution } from "../market.js";
test("selection changes highlighted price bucket and rank",()=>{const offers=[10000,20000,30000].map(price=>({price,condition:"new"}));assert.equal(distribution(offers.map(x=>x.price),20000).filter(b=>b.selected).length,1);assert.equal(analyzeOffer(offers[1],offers,[],9).rank,50);});
test("low price requires five same-condition completed sales",()=>{const o={price:10000,condition:"new"};const sold=Array.from({length:5},()=>({price:3000,conditionType:"new"}));assert.equal(analyzeOffer(o,[o],sold,10).label,"저가 주의 높음");assert.equal(analyzeOffer(o,[o],sold.slice(0,4),10).label,"판단 보류");assert.equal(analyzeOffer({...o,condition:"unknown"},[o],sold,10).label,"판단 보류");});
