// The league of GenieLamp 3: the levels of the game and the engines, everyone against neighbours, each deal twice.
//   node scripts/league3.mjs play PAIRING,PAIRING... PAIRS PROCESSES   a pairing is a:b; results add up in league3.jsonl
//   node scripts/league3.mjs table
// Players: random easy medium hard expert (the game's own levels), v2 (genielamp.js), fast, max; with @MS for the time a move.
// Three ratings, by the points the second player gets before comparing (0 is the game's own rule). Moving first is worth
// about 3 points, so with 0 the seat decides most games between strong players and hides who is stronger. Leads are whole
// numbers and a tie goes to the second player, so 2 and 2.5 are the same rule.
import { spawn } from 'node:child_process';
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { SQUARE, applyMove, isOver, newGame, score } from '../game/src/engine.js';
import { chooseMove } from '../game/src/bot.js';
import { fastMove } from '../game/src/fast.js';
import { openEngine } from '../engine.mjs';
import { seeded } from './seeded.mjs';
import { createEngine } from '../genielamp.js';

const KOMIS = [0, 1.5, 2.5], ANCHOR = ['hard', 1000], BOOK = fileURLToPath(new URL('../league3.jsonl', import.meta.url)), SELF = fileURLToPath(import.meta.url);
const read = () => (existsSync(BOOK) ? readFileSync(BOOK, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);

const aims = (id) => /^(fast|max)/.test(id); // plays differently when the komi differs
async function player(id, komi) {
  const [name, time] = id.split('@'); const ms = Number(time ?? 200);
  if (name === 'random') return { move: (s, rng) => chooseMove(s, 0, rng), end() {} };
  if (['easy', 'medium', 'hard', 'expert'].includes(name)) return { move: (s, rng) => fastMove(s, name, rng), end() {} };
  if (name === 'v2') { const e = createEngine(SQUARE); return { move: (s) => e.bestMove(s, { ms }), end() {} }; }
  const e = await openEngine(name, { komi, memory: 64 }); return { move: (s) => e.bestMove(s, { ms }), end: () => e.close() };
}

async function games(a, b, from, to, step, komi) {
  const bots = [await player(a, komi), await player(b, komi)], counts = aims(a) || aims(b) ? [komi] : KOMIS;
  for (let g = from; g < to; g += step) for (const seat of [0, 1]) {
    const rng = seeded(4242 + g * 7919); let s = newGame(rng, SQUARE);
    while (!isOver(s)) s = applyMove(s, await bots[s.turn ^ seat].move(s, rng));
    const t = score(s), lead = t[0].total - t[1].total;
    for (const k of counts) console.log(JSON.stringify({ first: seat ? b : a, second: seat ? a : b, deal: g, komi: k, lead, won: lead > k ? 1 : 0 }));
  }
  for (const bot of bots) bot.end();
}

const run = (args) => new Promise((resolve, reject) => {
  const p = spawn(process.execPath, [SELF, ...args.map(String)], { stdio: ['ignore', 'pipe', 'inherit'] }); let text = '';
  p.stdout.on('data', (d) => { text += d; const lines = text.split('\n'); text = lines.pop(); for (const l of lines) appendFileSync(BOOK, l + '\n'); });
  p.on('close', (code) => (code ? reject(new Error(`exit ${code}`)) : resolve()));
});

function ratings(rows) {
  const names = [...new Set(rows.flatMap((r) => [r.first, r.second]))], n = names.length, at = Object.fromEntries(names.map((x, i) => [x, i])), K = Math.log(10) / 400;
  const x = new Array(n + 1).fill(0); let inverse;
  for (let round = 0; round < 80; round++) {
    const g = new Array(n + 1).fill(0), h = Array.from({ length: n + 1 }, () => new Array(n + 1).fill(0));
    for (let i = 0; i <= n; i++) { g[i] -= x[i] * 0.02; h[i][i] += 0.02; }
    for (const r of rows) {
      const a = at[r.first], b = at[r.second], p = 1 / (1 + Math.exp(-(x[a] - x[b] + x[n]))), w = p * (1 - p), signs = [[a, 1], [b, -1], [n, 1]];
      for (const [i, si] of signs) { g[i] += si * (r.won - p); for (const [j, sj] of signs) h[i][j] += si * sj * w; }
    }
    inverse = invert(h); for (let i = 0; i <= n; i++) { let step = 0; for (let j = 0; j <= n; j++) step += inverse[i][j] * g[j]; x[i] += Math.max(-2, Math.min(2, step)); }
  }
  const zero = at[ANCHOR[0]] ?? 0;
  const list = Object.fromEntries(names.map((name, i) => [name, { elo: ANCHOR[1] + (x[i] - x[zero]) / K, error: 1.96 * Math.sqrt(Math.max(0, inverse[i][i] + inverse[zero][zero] - 2 * inverse[i][zero])) / K }]));
  return { list, first: x[n] / K };
}
function table() {
  const rows = read(), by = KOMIS.map((k) => { const some = rows.filter((r) => r.komi === k); return { k, some, ...ratings(some) }; }), last = by.at(-1);
  console.log(`${'player'.padEnd(14)}${by.map((c) => `komi ${c.k}`.padStart(14)).join('')}`);
  for (const name of Object.keys(last.list).sort((a, b) => last.list[b].elo - last.list[a].elo)) console.log(name.padEnd(14) + by.map((c) => { const r = c.list[name]; return (r ? `${r.elo.toFixed(0)} +-${r.error.toFixed(0)}` : '-').padStart(14); }).join(''));
  console.log(`${'first seat'.padEnd(14)}${by.map((c) => c.first.toFixed(0).padStart(14)).join('')}\n`);
  for (const c of by) { const met = {}; for (const r of c.some) { const [a, b] = [r.first, r.second].sort(); const m = met[`${a} ${b}`] ??= { n: 0, a: 0 }; m.n++; m.a += (r.first === a) === Boolean(r.won) ? 1 : 0; }
    for (const [k, m] of Object.entries(met)) { const [a, b] = k.split(' '); console.log(`komi ${c.k}: ${a} against ${b} ${m.a} of ${m.n} (${(100 * m.a / m.n).toFixed(1)}%)`); } }
}
function invert(a) {
  const n = a.length, m = a.map((row, i) => [...row, ...row.map((_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < n; i++) {
    let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(m[r][i]) > Math.abs(m[p][i])) p = r; [m[i], m[p]] = [m[p], m[i]];
    const d = m[i][i]; for (let c = 0; c < 2 * n; c++) m[i][c] /= d;
    for (let r = 0; r < n; r++) { if (r === i) continue; const k = m[r][i]; if (k) for (let c = 0; c < 2 * n; c++) m[r][c] -= k * m[i][c]; }
  }
  return m.map((row) => row.slice(n));
}
const [role, ...rest] = process.argv.slice(2);
if (role === 'games') await games(rest[0], rest[1], +rest[2], +rest[3], +rest[4], +rest[5]);
else if (role === 'play') {
  const pairs = +rest[1], procs = +rest[2], jobs = [], known = read();
  for (const p of rest[0].split(',')) { const [a, b] = p.split(':'); const before = Math.max(-1, ...known.filter((r) => [r.first, r.second].includes(a) && [r.first, r.second].includes(b)).map((r) => r.deal)) + 1; for (let i = 0; i < pairs; i++) for (const k of aims(a) || aims(b) ? KOMIS : [0]) jobs.push(['games', a, b, before + i, before + i + 1, 1, k]); }
  await Promise.all(Array.from({ length: procs }, async () => { while (jobs.length) await run(jobs.shift()); }));
  table();
} else table();
