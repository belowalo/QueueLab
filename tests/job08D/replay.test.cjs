const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const entry = path.resolve(__dirname, "../../public/warsaw-demo/index.html");
const html = fs.readFileSync(entry, "utf8");
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function boot() {
  const elements = new Map();
  const selected = { scenario: { value: "loss" }, side: { value: "bid" } };
  function element(id) {
    if (!elements.has(id)) {
      elements.set(id, {
        value: "0",
        max: "4",
        listeners: {},
        attributes: {},
        addEventListener(kind, callback) { this.listeners[kind] = callback; },
        setAttribute(name, value) { this.attributes[name] = value; },
      });
    }
    return elements.get(id);
  }
  const document = {
    getElementById: element,
    querySelector: selector => selected[selector.includes("scenario") ? "scenario" : "side"],
    querySelectorAll: selector => [element(selector.includes("scenario") ? "scenario" : "side")],
  };
  const context = vm.createContext({ document });
  vm.runInContext(source, context, { filename: entry });
  return {
    element,
    evaluate: expression => vm.runInContext(expression, context),
    advance: () => element("advance").listeners.click(),
    change(name, value) {
      selected[name].value = value;
      element(name).listeners.change();
    },
    scrub(step) {
      element("timeline").value = String(step);
      element("timeline").listeners.input();
    },
  };
}

test("entry has native controls and needs no network resources", () => {
  assert.match(html, /<input id="timeline" type="range"/);
  assert.match(html, /<label for="timeline">Replay time<\/label>/);
  assert.equal([...html.matchAll(/<details\b/g)].length, 2);
  assert.doesNotMatch(html, /<(?:img|script|iframe)[^>]+src=|<link\b|@import|fetch\(/i);
});

test("initial aggregates and order counts match with different composition", () => {
  const app = boot();
  assert.equal(app.element("market-a").innerHTML, app.element("market-b").innerHTML);
  assert.match(app.element("composition-a").innerHTML, /45%/);
  assert.match(app.element("composition-b").innerHTML, /80%/);
  assert.match(app.element("outcome").innerHTML, /Outcome hidden/);
});

test("cutoff is strict and future changes leave the early view intact", () => {
  const app = boot();
  assert.equal(app.evaluate('snapshot("b", "bid", scenarios.loss, 15).depth'), 100);
  assert.equal(app.evaluate('snapshot("b", "bid", scenarios.loss, 16).depth'), 20);
  assert.equal(app.evaluate('snapshot("b", "bid", [{time:23,kind:"reset",books:["b"]}], 16).depth'), 100);
});

test("depth loss reveals only at endpoint and replay restores the hidden state", () => {
  const app = boot();
  for (let step = 1; step < 4; step += 1) {
    app.advance();
    assert.match(app.element("outcome").innerHTML, /Outcome hidden/);
  }
  assert.match(app.element("event").textContent, /cancellation and execution/);
  app.advance();
  assert.match(app.element("outcome").innerHTML, /No half-depth loss[\s\S]*55 shares/);
  assert.match(app.element("outcome").innerHTML, /class="loss">Depth loss[\s\S]*20 shares/);
  assert.equal(app.element("timeline").attributes["aria-valuetext"], "30 seconds");
  app.advance();
  assert.match(app.element("outcome").innerHTML, /Outcome hidden/);
});

test("improvement and fixed-price loss can coexist on either side", () => {
  const app = boot();
  app.change("scenario", "better");
  app.scrub(2);
  assert.match(app.element("market-a").innerHTML, /100\.01 PLN[\s\S]*60 shares[\s\S]*100 shares/);
  app.change("side", "ask");
  assert.match(app.element("anchor").textContent, /100\.10 PLN/);
  app.scrub(4);
  const outcome = app.element("outcome").innerHTML;
  assert.equal([...outcome.matchAll(/Better quote at 100\.09 PLN/g)].length, 2);
  assert.match(outcome, /class="loss">Depth loss[\s\S]*20 shares/);
  app.change("scenario", "loss");
  assert.equal(app.element("timeline").value, "0");
});

test("restoration across an epoch still yields two unknown outcomes", () => {
  const app = boot();
  app.change("scenario", "reset");
  app.scrub(3);
  assert.match(app.element("market-a").innerHTML, /Unavailable[\s\S]*Unknown/);
  assert.match(app.element("outcome").innerHTML, /Outcome hidden/);
  app.scrub(4);
  assert.match(app.element("market-a").innerHTML, /75 shares/);
  assert.equal([...app.element("outcome").innerHTML.matchAll(/Unknown after reset/g)].length, 2);
});

test("valid zero depth and ties count as loss", () => {
  const app = boot();
  const verdict = depth => app.evaluate(`compare({valid:true,epoch:0,depth:100},{valid:true,epoch:0,depth:${depth}})`);
  assert.equal(verdict(0), "loss");
  assert.equal(verdict(50), "loss");
  assert.equal(verdict(51), "stable");
});
