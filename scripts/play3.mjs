// Fast and Max against the game's own rules: whole games of Fast against Max. Every move must be legal, and once an
// engine says it is certain, the game must end with exactly that lead.
//   node scripts/play3.mjs [games]
import { openEngine } from '../engine.mjs';
import { SQUARE, newGame, applyMove, isOver, score, legalMoves } from '../game/src/engine.js';
const games = Number(process.argv[2] ?? 6), bots = [await openEngine('fast', { cores: 2 }), await openEngine('max', { cores: 2 })];
let moves = 0, right = 0;
for (let g = 0; g < games; g++) {
  let s = newGame(Math.random, SQUARE), said = null;
  while (!isOver(s)) {
    const m = await bots[(s.turn + g) % 2].bestMove(s, { ms: 100 });
    if (!legalMoves(s).some((x) => x.slot === m.slot && x.cell === m.cell)) throw new Error('illegal ' + JSON.stringify(m));
    if (m.certain && said === null) said = s.turn === 0 ? m.points : -m.points;
    s = applyMove(s, m); moves++;
  }
  const t = score(s); if (said !== t[0].total - t[1].total) throw new Error(`announced ${said}, ended ${t[0].total - t[1].total}`); right++;
}
console.log(`${games} games, ${moves} legal moves, ${right} ended exactly as announced`); for (const b of bots) b.close();
