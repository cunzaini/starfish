/* Non-browser checks of the real frontend's pure logic and async isolation.
   Run: node server/test_live_ui.cjs (or node test_live_ui.cjs from server/). */
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'live.js'), 'utf8');
const html = fs.readFileSync(path.join(root, 'live.html'), 'utf8');
const css = fs.readFileSync(path.join(root, 'live.css'), 'utf8');
const pure = source.split('//@pure-start')[1].split('//@pure-end')[0];
const context = vm.createContext({ ARMS: Array.from({length: 6}, (_, action) => ({action})) });
vm.runInContext(pure + '\nthis.helpers = {normaliseAllowed, largestRemainder, exactProb, checkRouteEvent};', context);
const {normaliseAllowed, largestRemainder, exactProb, checkRouteEvent} = context.helpers;
const array = (items) => Array.from(items);
let assertions = 0;
function check(condition) { assert.ok(condition); assertions++; }
function equal(actual, expected) { assert.deepEqual(actual, expected); assertions++; }

// Deterministic random distributions and all 63 nonempty subsets.
let seed = 1208;
function random() { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; }
for (let mask = 1; mask < 64; mask++) {
  const subset = Array.from({length: 6}, (_, i) => i).filter((i) => mask & (1 << i));
  for (let trial = 0; trial < 80; trial++) {
    const probs = Array(6).fill(0);
    subset.forEach((i) => { probs[i] = random() ** 6; });
    const total = probs.reduce((a, b) => a + b, 0);
    subset.forEach((i) => { probs[i] /= total; });
    const shares = array(largestRemainder(probs, subset));
    equal(shares.reduce((sum, share) => sum + (share || 0), 0), 100);
    for (let i = 0; i < 6; i++) {
      if (subset.includes(i)) check(Number.isInteger(shares[i]) && shares[i] >= 0);
      else equal(shares[i], null);
    }
    const action = probs.indexOf(Math.max(...probs));
    checkRouteEvent({type:'step', allowed_actions:subset, router_probs:probs,
                     action, router_choice:action, forced:false}, subset);
    assertions++;
  }
}
equal(array(normaliseAllowed([4, 0, 4])), [0, 4]);
equal(array(normaliseAllowed([], [0, 2, 4])), [0, 2, 4]);
equal(array(largestRemainder([1/3, 0, 1/3, 0, 1/3, 0], [0, 2, 4])), [34, null, 33, null, 33, null]);
equal(array(largestRemainder(Array(6).fill(0), [0, 2, 4])), [0, null, 0, null, 0, null]);
equal(exactProb(1), '1');
const expected = [0, 2, 4];
const event = {type:'step', allowed_actions:expected, router_probs:[.6,0,.25,0,.15,0],
               action:0, router_choice:0, forced:false};
for (const bad of [
  {...event, allowed_actions:undefined}, {...event, allowed_actions:[]},
  {...event, allowed_actions:[0,2,5]}, {...event, allowed_actions:['0',2,4]},
  {...event, router_probs:[.6,.01,.25,0,.15,0]},
  {...event, router_probs:[.5,0,.25,0,.15,0]},
  {...event, action:5, router_choice:5}, {...event, action:4, router_choice:4},
  {...event, router_choice:2}, {...event, forced:true},
  {...event, router_probs:[NaN,0,.25,0,.15,0]},
]) { assert.throws(() => checkRouteEvent(bad, expected)); assertions++; }
assert.throws(() => checkRouteEvent({type:'start'}, expected)); assertions++;
checkRouteEvent({type:'start', allowed_actions:expected}, expected); assertions++;

// Read the actual allowedOf declaration; a history event must override current choices.
const allowedDeclaration = source.slice(source.indexOf('  const allowedOf ='), source.indexOf('  const subsetText ='));
vm.runInContext('let requestAllowed=[0,2,4]; let current=[1,3,5]; const selectedActions=()=>current;\n' +
                allowedDeclaration + '\nthis.allowedOf = allowedOf;', context);
equal(array(context.allowedOf(event)), [0,2,4]);
equal(array(context.allowedOf(null)), [1,3,5]);
equal(array(context.allowedOf({})), [0,2,4]);

// HTML/JS resource and element references stay consistent, without starting a browser.
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
equal(new Set(ids).size, ids.length);
for (const match of source.matchAll(/(?:\$\("#|getElementById\(")([\w-]+)"/g)) check(ids.includes(match[1]));
for (const match of html.matchAll(/(?:src|href)="([\w.-]+\.(?:js|css))"/g)) check(fs.existsSync(path.join(root, match[1])));
for (const old of ['policyTabs', 'refBox', 'CUDA 预生成', 'Decision Token:', '模拟演示']) {
  check(!html.includes(old)); check(!source.includes(old));
}
check(source.includes('fd.append("policy", "eye")'));
check(source.includes('fd.append("allowed_actions", JSON.stringify(allowedSnapshot))'));
check(source.includes('checked aria-label='));
check(source.includes('inp.disabled = running'));
check(source.includes('!hasActions'));
check(css.includes('.lv-action-grid'));
check(css.includes('.rt-accts li.off'));
check(css.includes('.rt-hub .hub-bar.off'));

// Test the real NDJSON reader in isolation. Stale and invalid streams are cancelled.
const readFunction = source.slice(source.indexOf('  async function readNDJSON('), source.indexOf('  function onEvent('));
const streamContext = vm.createContext({TextDecoder, gen: 1, events: [],
  onEvent(line) { this.events.push(line); }});
// Bind onEvent with lexical events to avoid relying on receiver semantics.
vm.runInContext('onEvent = (line) => events.push(line);\n' + readFunction + '\nthis.read = readNDJSON;', streamContext);
function body(read) {
  const state = {cancelled:false, released:false};
  state.reader = {read, async cancel(){state.cancelled=true;}, releaseLock(){state.released=true;}};
  return {state, getReader:()=>state.reader};
}
const chunk = (text) => ({value: new TextEncoder().encode(text), done:false});
(async () => {
  let calls = 0;
  const valid = body(async () => calls++ === 0 ? chunk('{"type":"start"}\n') : {done:true});
  await streamContext.read(valid, 1);
  equal(array(streamContext.events), ['{"type":"start"}']);
  check(!valid.state.cancelled && valid.state.released);
  streamContext.events.length = 0;
  const stale = body(async () => { streamContext.gen = 2; return chunk('old-token\n'); });
  await streamContext.read(stale, 1);
  equal(array(streamContext.events), []);
  check(stale.state.cancelled && stale.state.released);
  streamContext.gen = 3;
  vm.runInContext('onEvent=()=>{throw new Error("invalid router event");};', streamContext);
  const invalid = body(async () => chunk('bad\n'));
  await assert.rejects(streamContext.read(invalid, 3), /invalid router event/);
  check(invalid.state.cancelled && invalid.state.released);
  check(source.includes('if (generation === gen)'));
  check(source.includes('if (g === gen)'));
  console.log(`OK: ${assertions} assertions; 63 subsets, async isolation, UI/API contract`);
})().catch((error) => {console.error(error); process.exitCode = 1;});
