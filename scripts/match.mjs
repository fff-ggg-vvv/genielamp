// The engine against another bot, every deal played twice with the seats swapped.
//   node scripts/match.mjs [opponent] [pairs] [ms per move] [processes] [square|hex|tri|rhomb] [seed] [opponent's ms]
// Opponents: expert (the older expert), hard, master, guard..., a JSON file of weights for the same engine, or
// another version of genielamp.js (full path, ending in .js), to see whether a change to the engine helps.
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { VARIANTS, applyMove, isOver, newGame, score, winner } from '../game/src/engine.js';
import { chooseMove, expertMove } from '../game/src/bot.js';
import { createEngine } from '../genielamp.js';
import { STYLES, styledMove } from '../game/scripts/tune/bots.mjs';
import { seeded } from '../game/scripts/tune/play.mjs';

const [who = 'expert', pairs = 20, ms = 300, procs = 2, board = 'square', seed = 1, theirs = ms, part] = process.argv.slice(2);
const v = VARIANTS[board];

async function opponent() {
  if (who.endsWith('.js')) { const e = (await import(who)).createEngine(v); return (s) => e.bestMove(s, { ms: +theirs }); }
  if (who.endsWith('.json')) { const e = createEngine(v, { weights: JSON.parse(readFileSync(who, 'utf8')) }); return (s) => e.bestMove(s, { ms: +theirs }); }
  if (who === 'expert') return (s, rng) => expertMove(s, +theirs, rng);
  if (who === 'hard') return (s, rng) => chooseMove(s, 2, rng);
  return (s, rng) => styledMove(s, STYLES[who], rng);
}

if (part !== undefined) {
  const engine = createEngine(v);
  const other = await opponent();
  const sum = { wins: 0, first: 0, games: 0, margin: 0, depth: 0, moves: 0 };
  for (let g = +part; g < +pairs; g += +procs) {
    for (const seat of [0, 1]) {
      const rng = seeded(+seed + g * 7919);
      let s = newGame(rng, v);
      while (!isOver(s)) {
        const report = {};
        s = applyMove(s, s.turn === seat ? engine.bestMove(s, { ms: +ms, report }) : other(s, rng));
        if (report.depth && s.last.player === seat && !report.proven) { sum.depth += report.depth; sum.moves += 1; }
      }
      const t = score(s);
      sum.games += 1;
      sum.margin += t[seat].total - t[1 - seat].total;
      if (winner(s) === seat) { sum.wins += 1; if (seat === 0) sum.first += 1; }
    }
  }
  console.log(JSON.stringify(sum));
} else {
  const parts = await Promise.all(Array.from({ length: +procs }, (_, i) => new Promise((resolve, reject) => {
    const p = spawn(process.execPath, [fileURLToPath(import.meta.url), who, pairs, ms, procs, board, seed, theirs, i].map(String), { stdio: ['ignore', 'pipe', 'inherit'] });
    let text = '';
    p.stdout.on('data', (d) => { text += d; });
    p.on('close', (code) => (code ? reject(new Error(`exit ${code}`)) : resolve(JSON.parse(text))));
  })));
  const s = parts.reduce((a, b) => Object.fromEntries(Object.keys(a).map((k) => [k, a[k] + b[k]])));
  const share = s.wins / s.games;
  const error = Math.sqrt((share * (1 - share)) / s.games);
  console.log(`${board}, engine (${ms} ms a move) against ${who} (${theirs} ms): ${s.wins} of ${s.games} won = ${(100 * share).toFixed(1)}% +- ${(196 * error).toFixed(1)}`);
  console.log(`  moving first ${s.first} of ${s.games / 2}, second ${s.wins - s.first} of ${s.games / 2}; average margin ${(s.margin / s.games).toFixed(2)}; average depth ${(s.depth / Math.max(1, s.moves)).toFixed(1)}`);
}
