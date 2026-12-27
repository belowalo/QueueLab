const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '../../research/15D');
const {studies, calculate} = require(path.join(root, 'example.js'));
const evaluate = (i, q=40, reset=false, missing=false) => calculate(i, studies[i].pairs, q, reset, missing);

function near(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} vs ${expected}`);
}

test('the registered arms use five fixed left-minus-right contrasts', () => {
  assert.deepEqual(Object.values(studies).map(s => s.arms), [
    ['Aggregate plus count', 'Order-aware'], ['Adjusted prevalence', 'Aggregate plus count'],
    ['Delayed 100 ms', 'Clean count'], ['Scratch', 'Masked'], ['PEKAO only', 'Four sources'],
  ]);
  assert.equal(studies[4].pairs.length, 3);
  assert.deepEqual(studies[2].pairs[0][0], [30, 30, 30, 30]);
  assert.deepEqual(studies[2].pairs[0][1], studies[3].pairs[0][1]);
});

test('recompute all five receipts from integer percentage-point errors', () => {
  const expected = [1075/60000, .12, 6550/60000, 11075/180000, 2525/60000];
  for (let i=1; i<=5; i++) {
    const {daily, gain, explanation} = evaluate(i);
    const rows = studies[i].pairs;
    const perSeed = rows.map(([left, right]) => {
      const delta = [100,0,100,0].map((truth,k) => (left[k]-truth)**2 - (right[k]-truth)**2);
      return (delta[0]+delta[1]+delta[2]+3*delta[3])/60000;
    });
    near(gain, perSeed.reduce((a,b)=>a+b,0)/rows.length);
    near(gain, expected[i-1]);
    assert.deepEqual(daily.map(day=>day.count), [3,1]);
    assert.equal(explanation.includes('increases loss'), i===3);
  }
});

test('half-depth equality, recovery, empty observed level and interrupted epoch', () => {
  assert.equal(evaluate(1,50).labels[0], 1);
  assert.equal(evaluate(1,51).labels[0], 0);
  assert.equal(evaluate(1,0).labels[0], 1);
  assert.equal(evaluate(1,120).labels[0], 0);
  for (let i=1;i<=5;i++) {
    assert.equal(evaluate(i,0,true).labels[0], null);
    near(evaluate(i,0,true).gain, evaluate(i,120,true).gain);
  }
});

test('100 ms unavailable prefix censors both arms with original known outcome', () => {
  const {labels,mask,daily} = evaluate(3,40,false,true);
  assert.equal(labels[0], 1);
  assert.deepEqual(mask, [false,true,true,true]);
  near(daily[0].losses[0], (.35**2 + .5**2)/2);
  near(daily[0].losses[1], (.15**2 + .5**2)/2);
  assert.equal(evaluate(2,40,false,true).mask[0], true);
});

test('date weighting, reversed effects, ties and paired seed averaging', () => {
  const forecast = [[[100,0,100,100],[100,0,100,0]]];
  near(calculate(1,forecast,40,false,false).gain, .5);
  const reversed = calculate(3,[[forecast[0][1],forecast[0][0]]],40,false,false);
  near(reversed.gain, -.5);
  assert.match(reversed.explanation,/reduces/);
  assert.match(calculate(1,[[forecast[0][0],forecast[0][0]]],40,false,false).explanation,/tie/);
  const seeds = studies[4].pairs;
  const ensemble = [0,1].map(arm=>[0,1,2,3].map(k=>seeds.reduce((s,p)=>s+p[arm][k],0)/3));
  assert.ok(Math.abs(evaluate(4).gain - calculate(4,[ensemble],40,false,false).gain) > .0001);
});

test('local entry dependency inventory and visible fictional labeling', () => {
  const html = fs.readFileSync(path.join(root,'index.html'),'utf8');
  const js = fs.readFileSync(path.join(root,'example.js'),'utf8');
  assert.deepEqual([...html.matchAll(/(?:href|src)="([^"]+)"/g)].map(m=>m[1]), ['example.js']);
  assert.doesNotMatch(html+js, /@import|url\(|fetch\(|XMLHttpRequest|WebSocket|https?:\/\//i);
  assert.match(html,/Fictional inputs only/);
  assert.match(html,/Fictional paired Brier scores/);
  assert.equal([...html.matchAll(/name="study"/g)].length,5);
  assert.equal(new Set([...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1])).size,
               [...html.matchAll(/ id="([^"]+)"/g)].length);
});
