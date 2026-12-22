// Fits the evaluation weights to games the engine plays against itself (the idea of chess engines' "Texel tuning",
// with a plain least-squares fit, so it takes minutes on one core and needs no training hardware).
//   node scripts/tune.mjs [games] [positions seen per move] [square|hex|tri|rhomb] [seed] > weights.json
import { VARIANTS, applyMove, isOver, legalMoves, newGame, score } from '../game/src/engine.js';
import { DEFAULT_WEIGHTS, FEATURES, createEngine } from '../genielamp.js';
import { seeded } from '../game/scripts/tune/play.mjs';

const [games = 400, nodes = 3000, board = 'square', seed = 77] = process.argv.slice(2);
const v = VARIANTS[board];
const engine = createEngine(v, { tableBits: 18 });
const F = FEATURES.length;
const n = F * 2;
const A = Array.from({ length: n }, () => new Float64Array(n));
const y = new Float64Array(n);
let rows = 0;
let before = 0;
for (let g = 0; g < +games; g++) {
  const rng = seeded(+seed + g * 7919);
  let s = newGame(rng, v);
  const seen = [];
  while (!isOver(s)) {
    const { x, lead, left } = engine.features(s);
    // The search ends in positions like any other, so stray now and then to see more than the best lines.
    if (left >= 3) seen.push({ x, lead, left, player: s.turn });
    const all = legalMoves(s);
    const stray = left > 5 && rng() < (seen.length <= 2 ? 0.7 : 0.12);
    s = applyMove(s, stray ? all[Math.floor(rng() * all.length)] : engine.bestMove(s, { nodes: +nodes }));
    if (stray) seen.length = Math.max(0, seen.length - 1); // what followed a random move says nothing about the position before it
  }
  const t = score(s);
  const final = t[0].total - t[1].total;
  for (const { x, lead, left, player } of seen) {
    const phase = left / v.slots.length;
    const target = 100 * ((player === 0 ? final : -final) - lead);
    const row = [...x.map((f) => f * (1 - phase)), ...x.map((f) => f * phase)];
    const guess = row.reduce((sum, f, i) => sum + f * DEFAULT_WEIGHTS[i % F][i < F ? 0 : 1], 0);
    before += (target - guess) ** 2;
    for (let i = 0; i < n; i++) { if (!row[i]) continue; y[i] += row[i] * (target - guess); for (let j = 0; j < n; j++) A[i][j] += row[i] * row[j]; }
    rows += 1;
  }
}
// Ridge regression around the present weights: with little evidence a weight stays where it is.
for (let i = 0; i < n; i++) A[i][i] += 60;
const m = A.map((row, i) => [...row, y[i]]);
for (let i = 0; i < n; i++) {
  let p = i;
  for (let r = i + 1; r < n; r++) if (Math.abs(m[r][i]) > Math.abs(m[p][i])) p = r;
  [m[i], m[p]] = [m[p], m[i]];
  for (let r = 0; r < n; r++) { if (r === i) continue; const k = m[r][i] / m[i][i]; for (let c = i; c <= n; c++) m[r][c] -= k * m[i][c]; }
}
const change = m.map((row, i) => row[n] / row[i]);
const weights = FEATURES.map((_, i) => [Math.round(DEFAULT_WEIGHTS[i][0] + change[i]), Math.round(DEFAULT_WEIGHTS[i][1] + change[F + i])]);
const saved = change.reduce((sum, c, i) => sum + c * y[i], 0);
console.error(`${rows} positions, typical miss ${(Math.sqrt(before / rows) / 100).toFixed(2)} points before, ${(Math.sqrt((before - saved) / rows) / 100).toFixed(2)} after`);
FEATURES.forEach((name, i) => console.error(`  ${name.padEnd(14)} ${JSON.stringify(DEFAULT_WEIGHTS[i])} becomes ${JSON.stringify(weights[i])}`));
console.log(JSON.stringify(weights));
