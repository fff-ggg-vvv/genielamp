// A league with one Elo table for the bots of the game and the versions of the search engine.
//   node scripts/league.mjs play a,b,c [pairs] [ms] [processes]   everyone meets everyone, each deal twice
//   node scripts/league.mjs play a:b,a:c [pairs] ...              only these pairings
//   node scripts/league.mjs table                                 the ratings from all games so far
// Players: random, easy, medium, hard, expert (the older expert), expert5s (the same with 5 s a move), or a file in
// versions/ without its ending. Results add up in league.jsonl.
// Moving first is a big advantage in this game, so the ratings are fitted together with the worth of the first seat.
import { spawn } from 'node:child_process';
import { appendFileSync, existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { SQUARE, applyMove, isOver, newGame, score, winner } from '../game/src/engine.js';
import { chooseMove, levelMove, expertMove } from '../game/src/bot.js';
import { seeded } from '../game/scripts/tune/play.mjs';

const SELF = fileURLToPath(import.meta.url);
const BOOK = fileURLToPath(new URL('../league.jsonl', import.meta.url));
const ANCHOR = ['hard', 1000];
const read = () => (existsSync(BOOK) ? readFileSync(BOOK, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);

async function player(name, ms) {
  if (name === 'random') return (s, rng) => chooseMove(s, 0, rng);
  if (['easy', 'medium', 'hard'].includes(name)) return (s, rng) => levelMove(s, name, rng);
  if (name === 'expert') return (s, rng) => expertMove(s, ms, rng);
  if (name === 'expert5s') return (s, rng) => expertMove(s, 5000, rng);
  const engine = (await import(new URL(`../versions/${name}.js`, import.meta.url))).createEngine(SQUARE);
  return (s) => engine.bestMove(s, { ms });
}

/** One process of a pairing: plays its share of the deals and prints a line of results for each seat order. */
async function games(a, b, from, to, step, ms) {
  const bots = [await player(a, ms), await player(b, ms)];
  const sums = [0, 1].map((seat) => ({ first: seat ? b : a, second: seat ? a : b, games: 0, wins: 0, margin: 0, ms }));
  for (let g = from; g < to; g += step) {
    for (const seat of [0, 1]) {
      const rng = seeded(31337 + g * 7919);
      let s = newGame(rng, SQUARE);
      while (!isOver(s)) s = applyMove(s, bots[s.turn ^ seat](s, rng));
      const t = score(s);
      sums[seat].games += 1;
      sums[seat].wins += winner(s) === 0 ? 1 : 0;
      sums[seat].margin += t[0].total - t[1].total;
    }
  }
  console.log(JSON.stringify(sums));
}

const run = (args) => new Promise((resolve, reject) => {
  const p = spawn(process.execPath, [SELF, ...args.map(String)], { stdio: ['ignore', 'pipe', 'inherit'] });
  let text = '';
  p.stdout.on('data', (d) => { text += d; });
  p.on('close', (code) => (code ? reject(new Error(`exit ${code}`)) : resolve(JSON.parse(text))));
});

async function play(list, pairs, ms, procs) {
  const names = list.split(',');
  const pairings = list.includes(':') ? names.map((p) => p.split(':')) : names.flatMap((a, i) => names.slice(i + 1).map((b) => [a, b]));
  for (const [a, b] of pairings) {
    // New deals every time the same two meet again.
    const before = read().filter((r) => r.first === a && r.second === b).reduce((n, r) => n + r.games, 0);
    const parts = await Promise.all(Array.from({ length: Math.min(procs, pairs) }, (_, i) => run(['games', a, b, before + i, before + pairs, procs, ms])));
    const both = [0, 1].map((seat) => parts.map((p) => p[seat]).reduce((x, y) => ({ ...x, games: x.games + y.games, wins: x.wins + y.wins, margin: x.margin + y.margin })));
    appendFileSync(BOOK, both.map((r) => `${JSON.stringify(r)}\n`).join(''));
    const won = both[0].wins + both[1].games - both[1].wins;
    console.log(`${a} against ${b}: ${won} of ${2 * pairs} (${((50 * won) / pairs).toFixed(0)}%), first seat won ${both[0].wins + both[1].wins}`);
  }
}

function table() {
  const rows = read();
  const names = [...new Set(rows.flatMap((r) => [r.first, r.second]))];
  const n = names.length;
  const at = Object.fromEntries(names.map((name, i) => [name, i]));
  const K = Math.log(10) / 400;
  // Newton's method on the likelihood of all results; the last unknown is the worth of moving first. A very weak pull
  // toward 1000 keeps the rating of somebody who never won or never lost finite.
  const x = new Array(n + 1).fill(0);
  let inverse;
  for (let round = 0; round < 60; round++) {
    const g = new Array(n + 1).fill(0);
    const h = Array.from({ length: n + 1 }, () => new Array(n + 1).fill(0));
    for (let i = 0; i <= n; i++) { g[i] -= x[i] * 0.02; h[i][i] += 0.02; }
    for (const r of rows) {
      const [a, b] = [at[r.first], at[r.second]];
      const p = 1 / (1 + Math.exp(-(x[a] - x[b] + x[n])));
      const w = r.games * p * (1 - p);
      const off = r.wins - r.games * p;
      const signs = [[a, 1], [b, -1], [n, 1]];
      for (const [i, si] of signs) { g[i] += si * off; for (const [j, sj] of signs) h[i][j] += si * sj * w; }
    }
    inverse = invert(h);
    for (let i = 0; i <= n; i++) { let step = 0; for (let j = 0; j <= n; j++) step += inverse[i][j] * g[j]; x[i] += Math.max(-2, Math.min(2, step)); }
  }
  const zero = at[ANCHOR[0]] ?? 0;
  const list = names.map((name, i) => ({
    name,
    elo: ANCHOR[1] + (x[i] - x[zero]) / K,
    error: (1.96 * Math.sqrt(Math.max(0, inverse[i][i] + inverse[zero][zero] - 2 * inverse[i][zero]))) / K,
    games: rows.filter((r) => r.first === name || r.second === name).reduce((s, r) => s + r.games, 0),
  })).sort((p, q) => q.elo - p.elo);
  console.log(`${'player'.padEnd(16)}   Elo   +-  games   (${ANCHOR[0]} = ${ANCHOR[1]}; moving first is worth ${(x[n] / K).toFixed(0)})`);
  for (const r of list) console.log(`${r.name.padEnd(16)} ${r.elo.toFixed(0).padStart(5)} ${r.error.toFixed(0).padStart(4)} ${String(r.games).padStart(6)}`);
}
function invert(a) {
  const n = a.length;
  const m = a.map((row, i) => [...row, ...row.map((_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(m[r][i]) > Math.abs(m[p][i])) p = r;
    [m[i], m[p]] = [m[p], m[i]];
    const d = m[i][i];
    for (let c = 0; c < 2 * n; c++) m[i][c] /= d;
    for (let r = 0; r < n; r++) { if (r === i) continue; const k = m[r][i]; if (k) for (let c = 0; c < 2 * n; c++) m[r][c] -= k * m[i][c]; }
  }
  return m.map((row) => row.slice(n));
}

const [role, ...rest] = process.argv.slice(2);
if (role === 'games') await games(rest[0], rest[1], +rest[2], +rest[3], +rest[4], +rest[5]);
else if (role === 'play') { await play(rest[0], +(rest[1] ?? 20), +(rest[2] ?? 60), +(rest[3] ?? 4)); table(); }
else table();
