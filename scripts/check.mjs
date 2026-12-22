// Checks the search engine against the rules in game/src/engine.js: node scripts/check.mjs [games per board]
// Every board: random games are replayed in both, comparing points, moves, protection and undo; the ends of games are
// solved by plain brute force and compared with the engine's answers.
import { VARIANTS, applyMove, isOver, legalMoves, newGame, score, winner } from '../game/src/engine.js';
import { createEngine } from '../genielamp.js';
import { seeded } from '../game/scripts/tune/play.mjs';

const games = Number(process.argv[2] ?? 60);
const leadOf = (s) => { const t = score(s); return t[s.turn].total - t[1 - s.turn].total; };
const same = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
const encode = (m) => m.slot | ((m.cell < 0 ? 31 : m.cell) << 5) | (m.rot << 10);
/** The final lead of the side to move, by trying everything with the game's own rules. */
function brute(s) {
  if (isOver(s)) return leadOf(s);
  let best = -Infinity;
  for (const m of legalMoves(s)) best = Math.max(best, -brute(applyMove(s, m)));
  return best;
}
const bits = (n) => n.toString(2).replaceAll('0', '').length;

for (const v of Object.values(VARIANTS)) {
  const engine = createEngine(v, { tableBits: 16 });
  const { inside } = engine;
  let positions = 0;
  let solved = 0;
  for (let g = 0; g < games; g++) {
    const rng = seeded(4242 + g * 7919);
    let s = newGame(rng, v);
    const trail = [];
    inside.load(s);
    while (!isOver(s)) {
      const here = inside.state();
      same(here.lead, leadOf(s), 'lead');
      // The guards worked out move by move are the same as those read off the board.
      const played = here.guard.map((m, c) => (c < v.cellCount && !s.board[c] ? m : 0));
      const fresh = createGuards(s);
      same(played, fresh, 'guards');
      // Every kind of result the rules allow is among the engine's moves, and each move wins the points it says.
      const start = here.ply * inside.ROOM;
      const count = inside.generate();
      const mine = Array.from({ length: count }, (_, i) => [inside.moves[start + i], inside.gains[start + i]]);
      const legal = legalMoves(s);
      const legalSet = new Set(legal.map(encode));
      for (const [m, gain] of mine) {
        if (!legalSet.has(m)) throw new Error('illegal move');
        same(gain, -leadOf(applyMove(s, inside.asMove(m))) - leadOf(s), 'gain');
      }
      const outcomes = (list) => [...new Set(list.map((m) => outcome(applyMove(s, m), v)))].sort();
      if (positions % 7 === 0) same(outcomes(mine.map(([m]) => inside.asMove(m))), outcomes(legal), 'moves');
      const left = bits(s.pyramid.reduce((m, t, i) => (t === null ? m : m | (1 << i)), 0));
      if (left <= 3 || (left === 4 && g % 10 === 0 && legal.length < 40)) {
        const truth = brute(s);
        const probe = createEngine(v, { tableBits: 12 });
        same(probe.finalLead(s), truth, `final lead with ${left} left`);
        same(probe.whoWins(s, 1e6), truth > 0 || (truth === 0 && s.turn === 1) ? s.turn : 1 - s.turn, 'winner');
        const best = probe.bestMove(s, { nodes: 1e7 });
        same(-brute(applyMove(s, best)), truth, 'best move');
        solved += 1;
      }
      const move = legal[Math.floor(rng() * legal.length)];
      trail.push(inside.state());
      inside.make(encode(move));
      s = applyMove(s, move);
      positions += 1;
    }
    same(inside.state().lead, leadOf(s), 'final lead');
    const t = score(s);
    same(winner(s), t[0].total > t[1].total ? 0 : 1, 'winner');
    while (trail.length) { inside.undo(); const was = trail.pop(); const now = inside.state(); same([now.lead, now.own, now.open, now.left, now.turn], [was.lead, was.own, was.open, was.left, was.turn], 'undo'); }
  }
  // Short searches from the opening always give a legal move.
  for (let g = 0; g < 5; g++) {
    let s = newGame(seeded(g), v);
    while (!isOver(s)) {
      const m = engine.bestMove(s, { nodes: 1500 });
      if (!legalMoves(s).some((l) => l.slot === m.slot && l.cell === m.cell && l.rot === m.rot)) throw new Error('illegal choice');
      s = applyMove(s, m);
    }
  }
  console.log(`${v.id}: ${positions} positions agree, ${solved} endings solved right`);
}

function createGuards(s) {
  const { v } = s;
  return Array.from({ length: 32 }, (_, c) => {
    if (c >= v.cellCount || s.board[c]) return 0;
    let m = 0;
    for (let d = 0; d < v.dirCount; d++) {
      const t = s.board[v.neighbours[c][d]];
      if (t && t.mask & (1 << ((d + v.dirCount / 2) % v.dirCount))) m |= 1 << d;
    }
    return m;
  });
}
/** All that matters for the future: owners, points, what guards the empty cells, and the pictures left in the pyramid. */
function outcome(s, v) {
  // Two equal tiles that uncover nothing are one move to the engine: compare what is on offer, not where it lay.
  const offer = s.pyramid.flatMap((id, i) => (id === null ? [] : [`${v.tiles[id].mask}${v.slots.some((slot, up) => slot.coveredBy.includes(i) && s.pyramid[up] !== null) ? `@${i}` : ''}`])).sort().join();
  return JSON.stringify([s.board.map((t) => t && [t.owner, t.crowns]), createGuards(s), offer]);
}
