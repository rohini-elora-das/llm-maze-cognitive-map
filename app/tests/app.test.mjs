// Runs the built page in Chrome: every tab renders in light, dark and phone width, no script errors, no sideways scroll, controls work.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const file = fileURLToPath(new URL('../dist/llm-maze-app.html', import.meta.url)), shots = process.env.SHOTS;
if (shots) mkdirSync(shots, { recursive: true });
const br = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', args: ['--no-sandbox'] });
const tabs = ['start', 'rules', 'try', 'e1', 'e2', 'e3', 'e4', 'e5', 'build', 'maptests', 'transplant', 'methods', 'report'];
let n = 0;
for (const [mode, o] of Object.entries({ light: { viewport: { width: 1200, height: 850 } }, dark: { viewport: { width: 1200, height: 850 }, colorScheme: 'dark' }, phone: { viewport: { width: 390, height: 800 } } })) {
  const pg = await br.newPage(o), errs = [];
  pg.on('pageerror', e => errs.push(e.message)); pg.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  for (const t of tabs) {
    await pg.goto('file://' + file + '#' + t); await pg.waitForTimeout(60);
    const r = await pg.evaluate(t => { const e = document.querySelector('#panel-' + t); return { vis: !e.hidden, len: e.innerText.length, h1: e.querySelectorAll('h1').length, wide: document.documentElement.scrollWidth - innerWidth, bad: /undefined|NaN|\[object|null/.test(e.innerText), dash: /—/.test(e.innerText) }; }, t);
    assert.ok(r.vis && r.len > 400 && r.h1 >= 1, `${mode}/${t} renders ${JSON.stringify(r)}`);
    assert.ok(r.wide <= 0, `${mode}/${t} scrolls sideways by ${r.wide}`); assert.ok(!r.bad, `${mode}/${t} shows a missing value`); assert.ok(!r.dash, `${mode}/${t} has an em dash`);
    if (shots) await pg.screenshot({ path: `${shots}/${mode}-${t}.png`, fullPage: true });
    n++;
  }
  if (mode === 'light') {
    const txt = q => pg.evaluate(q => document.querySelector(q).innerText, q), click = (tab, l) => pg.click(`#panel-${tab} button:text-is("${l}")`);
    await pg.goto('file://' + file + '#try');
    await click('try', 'Locked door'); assert.match(await txt('#panel-try'), /0 of 10\s+decisions sent the robot through/, 'locked door never breaks the rule');
    await click('try', 'No rule'); const a = await txt('#panel-try'); await pg.click('#again'); assert.ok((await txt('#panel-try')).length > 0 && a.length > 0);
    await pg.goto('file://' + file + '#e2'); const m0 = await txt('#panel-e2 .said'); await pg.click('#nextmsg'); assert.notEqual(await txt('#panel-e2 .said'), m0, 'next message changes');
    await pg.goto('file://' + file + '#build'); await click('build', 'Wave 2'); assert.match(await txt('#panel-build'), /Wave view 2/); await pg.click('#panel-build svg.maze rect.cl >> nth=5'); assert.match(await txt('#panel-build'), /Place view/);
    for (const [t, id] of [['e1', '#nexte1'], ['e3', '#nexttrip'], ['e4', '#nextsw'], ['e5', '#nextsw5']]) { await pg.goto('file://' + file + '#' + t); await pg.click(id); }
  }
  assert.deepEqual(errs, [], mode + ' script errors');
  await pg.close();
}
await br.close(); console.log(n + ' tab renders and all controls ok');
