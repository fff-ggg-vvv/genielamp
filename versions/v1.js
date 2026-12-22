// GenieLamp: a strong search engine for Battle of Castles, built on the ideas that make Stockfish strong:
//   - the board lives in 32-bit integers, and a move is made and taken back in place;
//   - iterative deepening, principal variation search with aspiration windows and a transposition table;
//   - moves are ordered by the table, the points they win, killers and history; late quiet moves are looked at less deep;
//   - a tapered hand-written evaluation, whose weights scripts/tune.mjs fits to games;
//   - the end of the game is solved exactly: first who wins, then by how much.
// Two things are special to this game. The board matters for the future only through its empty cells, so positions are
// named by what the empty cells see; and points already scored just add up, so the table keeps values relative to the
// score. Together they make many different games meet in the same table entry.
//
// No DOM and no dependencies. Every board shape works; the archived rule switches (chain, relay, study rules) do not:
// see `supports`.

export const supports = (state) => Boolean(state.v) && !state.chain && !state.relay && !state.rules && !state.colour
  && state.v.cellCount <= 25 && state.v.slots.length <= 25;

const POINT = 100;       // the evaluation counts in hundredths of a point
const INF = 1e6;
const DISCARD = 31;      // the cell of a move that throws the tile away
const ROOM = 1024;       // moves kept per ply
const TABLE_BITS = 20;
const EXACT = 1;
const AT_LEAST = 2;
const AT_MOST = 3;
const PROVEN = 100;      // table depth of values found by playing every line out
const TIME_UP = Symbol('time up');

export const FEATURES = [
  'tempo', 'gainMe', 'gainThem', 'secondMe', 'secondThem', 'roomDiff', 'lockedMe', 'lockedThem',
  'riskMe', 'riskThem', 'looseDiff', 'ownGroundDiff',
];
// Hundredths of a point per unit of each feature: [when the pyramid is empty, when it is full], tapered in between.
export const DEFAULT_WEIGHTS = [
  [120, 60], [75, 60], [-45, -40], [10, 10], [-25, -20], [12, 22],
  [-120, -60], [120, 60], [-10, -12], [10, 12], [-12, -18], [20, 25],
];

const popcount = (x) => {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
};
const lowest = (x) => 31 - Math.clz32(x & -x);

/** The engine for one board shape. It keeps its table between moves, so keep the engine too. */
export function createEngine(v, { weights = DEFAULT_WEIGHTS, tableBits = TABLE_BITS } = {}) {
  const cells = v.cellCount;
  const dirs = v.dirCount;
  const slots = v.slots.length;
  const half = dirs / 2;
  const full = 2 ** cells - 1;

  // The board: who is next to whom.
  const next = new Int8Array(32 * 8).fill(-1);  // [cell * 8 + dir]
  const dirTo = new Uint8Array(32 * 32);        // [cell * 32 + neighbour] -> dir
  const around = new Int32Array(32);            // every neighbour
  const beside = new Int32Array(32);            // neighbours that allow placing
  for (let c = 0; c < cells; c++) {
    for (let d = 0; d < dirs; d++) {
      const n = v.neighbours[c][d];
      next[c * 8 + d] = n;
      if (n < 0) continue;
      dirTo[c * 32 + n] = d;
      around[c] |= 1 << n;
      if (v.placeDirs.includes(d)) beside[c] |= 1 << n;
    }
  }

  // The tiles: equal pictures are one kind.
  const kindOf = [];
  const kinds = [];
  for (const tile of v.tiles) {
    let k = kinds.findIndex((other) => other.mask === tile.mask && other.crowns === tile.crowns);
    if (k < 0) { k = kinds.length; kinds.push({ mask: tile.mask, crowns: tile.crowns }); }
    kindOf[tile.id] = k;
  }
  const worth = Int32Array.from(kinds, (k) => 1 + k.crowns);
  const turns = kinds.map(() => []);            // the turns of a kind that look different
  const lies = new Uint8Array(kinds.length * 8 * 32); // arrows of a kind, turned, on a cell
  const all = (1 << dirs) - 1;
  kinds.forEach((kind, k) => {
    const seen = new Set();
    for (let rot = 0; rot < v.rotations; rot++) {
      const shift = rot * v.rotStep;
      const m = ((kind.mask << shift) | (kind.mask >> (dirs - shift))) & all;
      if (!seen.has(m)) { seen.add(m); turns[k].push(rot); }
      for (let c = 0; c < cells; c++) lies[((k * 8 + rot) << 5) | c] = v.orient ? v.orient(m, c) : m;
    }
  });

  // The pyramid: what covers a slot and what it covers.
  const coveredBy = new Int32Array(slots);
  const covers = new Int32Array(slots);
  v.slots.forEach((slot, s) => slot.coveredBy.forEach((c) => { coveredBy[s] |= 1 << c; covers[c] |= 1 << s; }));

  // Random numbers that name positions.
  let seed = 0x1b873593;
  const random = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) | 0;
  };
  const randoms = (n) => Int32Array.from({ length: n }, random);
  const seenA = randoms(32 * 256); // an empty cell and the arrows that guard its neighbours from it
  const seenB = randoms(32 * 256);
  const tileA = randoms(32 * 32);  // a slot and the kind still in it
  const tileB = randoms(32 * 32);
  const sideA = random();
  const sideB = random();

  // The position. Whole numbers are kept per ply and copied; `guard` and `value` are changed in place.
  const DEPTH = 64;
  const own = new Int32Array(DEPTH * 2);        // cells of each player
  const rich = new Int32Array(DEPTH);           // cells with a diamond
  const richer = new Int32Array(DEPTH);         // cells with two or more
  const pyramid = new Int32Array(DEPTH);        // slots still filled
  const open = new Int32Array(DEPTH);           // slots that may be taken
  const pyrA = new Int32Array(DEPTH);
  const pyrB = new Int32Array(DEPTH);
  const lead = new Int32Array(DEPTH);           // points of the side to move minus the other's
  const made = new Int32Array(DEPTH);
  const guard = new Uint8Array(32);             // [empty cell]: directions in which the neighbour's arrow points back
  const value = new Uint8Array(32);             // points of the tile on a cell
  const inSlot = new Int32Array(32);            // kind
  let castles = 0;
  let ply = 0;
  let turn = 0;
  let left = 0;                                 // tiles left in the pyramid

  function load(state) {
    ply = 0;
    turn = state.turn;
    left = 0;
    castles = 0;
    own[0] = own[1] = rich[0] = richer[0] = pyramid[0] = open[0] = pyrA[0] = pyrB[0] = 0;
    guard.fill(0);
    value.fill(0);
    const points = [0, 0];
    state.board.forEach((tile, c) => {
      if (!tile) return;
      const bit = 1 << c;
      own[tile.owner] |= bit;
      value[c] = 1 + tile.crowns;
      points[tile.owner] += value[c];
      if (tile.crowns > 0) rich[0] |= bit;
      if (tile.crowns > 1) richer[0] |= bit;
      if (tile.castle) castles |= bit;
    });
    state.board.forEach((tile, c) => {
      if (!tile) return;
      for (let d = 0; d < dirs; d++) {
        const n = next[c * 8 + d];
        if ((tile.mask & (1 << d)) && n >= 0 && !state.board[n]) guard[n] |= 1 << ((d + half) % dirs);
      }
    });
    state.pyramid.forEach((id, s) => {
      if (id === null) return;
      const k = kindOf[id];
      inSlot[s] = k;
      pyramid[0] |= 1 << s;
      pyrA[0] ^= tileA[s * 32 + k];
      pyrB[0] ^= tileB[s * 32 + k];
      left += 1;
    });
    for (let s = 0; s < slots; s++) if ((pyramid[0] & (1 << s)) && !(coveredBy[s] & pyramid[0])) open[0] |= 1 << s;
    lead[0] = points[turn] - points[1 - turn];
  }

  // A move is one number: slot, cell << 5, turn of the tile << 10.
  function make(move) {
    const slot = move & 31;
    const cell = (move >>> 5) & 31;
    const at = ply * 2;
    const to = at + 2;
    const kind = inSlot[slot];
    let mine = own[at + turn];
    let theirs = own[at + 1 - turn];
    let gain = 0;
    rich[ply + 1] = rich[ply];
    richer[ply + 1] = richer[ply];
    if (cell !== DISCARD) {
      const taken = mine | theirs;
      const arrows = lies[((kind * 8 + (move >>> 10)) << 5) | cell];
      const prey = theirs & ~castles;
      const guarded = guard[cell];
      let flips = 0;
      gain = worth[kind];
      for (let m = arrows; m; m &= m - 1) {
        const d = lowest(m);
        const n = next[cell * 8 + d];
        if (n < 0) continue;
        const bit = 1 << n;
        if (!(taken & bit)) guard[n] |= 1 << (d >= half ? d - half : d + half);
        else if ((prey & bit) && !(guarded & (1 << d))) { flips |= bit; gain += 2 * value[n]; }
      }
      const bit = 1 << cell;
      mine |= flips | bit;
      theirs &= ~flips;
      value[cell] = worth[kind];
      if (worth[kind] > 1) rich[ply + 1] |= bit;
      if (worth[kind] > 2) richer[ply + 1] |= bit;
    }
    own[to + turn] = mine;
    own[to + 1 - turn] = theirs;
    const rest = pyramid[ply] & ~(1 << slot);
    let free = open[ply] & ~(1 << slot);
    for (let m = covers[slot] & rest; m; m &= m - 1) {
      const s = lowest(m);
      if (!(coveredBy[s] & rest)) free |= 1 << s;
    }
    pyramid[ply + 1] = rest;
    open[ply + 1] = free;
    pyrA[ply + 1] = pyrA[ply] ^ tileA[slot * 32 + kind];
    pyrB[ply + 1] = pyrB[ply] ^ tileB[slot * 32 + kind];
    lead[ply + 1] = -(lead[ply] + gain);
    made[ply] = move;
    ply += 1;
    turn = 1 - turn;
    left -= 1;
  }

  function undo() {
    ply -= 1;
    turn = 1 - turn;
    left += 1;
    const move = made[ply];
    const cell = (move >>> 5) & 31;
    if (cell === DISCARD) return;
    const taken = own[ply * 2] | own[ply * 2 + 1];
    for (let m = lies[((inSlot[move & 31] * 8 + (move >>> 10)) << 5) | cell]; m; m &= m - 1) {
      const d = lowest(m);
      const n = next[cell * 8 + d];
      if (n >= 0 && !(taken & (1 << n))) guard[n] &= ~(1 << (d >= half ? d - half : d + half));
    }
  }

  // The name of the position, in two numbers: what every empty cell sees, whose the tiles beside empty cells are and
  // what they are worth, the pyramid and the side to move. Tiles with no empty cell around them can never change again.
  let nameA = 0;
  let nameB = 0;
  function name() {
    const first = own[ply * 2];
    let a = pyrA[ply] ^ (turn ? sideA : 0);
    let b = pyrB[ply] ^ (turn ? sideB : 0);
    let live = 0;
    for (let m = full & ~(first | own[ply * 2 + 1]); m; m &= m - 1) {
      const c = lowest(m);
      live |= around[c];
      const i = (c << 8) | guard[c];
      a ^= seenA[i];
      b ^= seenB[i];
    }
    a = Math.imul(a ^ (first & live), 0x2c1b3c6d); a ^= a >>> 15;
    b = Math.imul(b ^ (first & live), 0x297a2d39); b ^= b >>> 14;
    a = Math.imul(a ^ (rich[ply] & live), 0x9e3779b1 | 0); a ^= a >>> 16;
    b = Math.imul(b ^ (rich[ply] & live), 0x85ebca6b | 0); b ^= b >>> 13;
    a = Math.imul(a ^ (richer[ply] & live), 0x7feb352d); a ^= a >>> 15;
    b = Math.imul(b ^ (richer[ply] & live), 0x165667b1); b ^= b >>> 16;
    nameA = a;
    nameB = b;
  }

  // The table: two places per name, the first for the deeper value. Values are relative to the lead.
  const buckets = 1 << (tableBits - 1);
  const tName = new Int32Array(buckets * 2);
  const tValue = new Int32Array(buckets * 2);
  const tInfo = new Int32Array(buckets * 2);    // move (13 bits) | kind of value << 13 | depth << 15 | age << 23
  let age = 0;
  const depthOf = (info) => (info >>> 15) & 255;

  function find(a, b) {
    const i = (a & (buckets - 1)) * 2;
    if (tInfo[i] && tName[i] === b) return i;
    if (tInfo[i + 1] && tName[i + 1] === b) return i + 1;
    return -1;
  }
  function keep(a, b, depth, bound, relative, move) {
    let i = (a & (buckets - 1)) * 2;
    if (tInfo[i] && tName[i] === b) {
      if (depth < PROVEN && depthOf(tInfo[i]) >= PROVEN) return;
    } else if (tInfo[i + 1] && tName[i + 1] === b) {
      if (depth < PROVEN && depthOf(tInfo[i + 1]) >= PROVEN) return;
      i += 1;
    } else if (tInfo[i] && (tInfo[i] >>> 23) === age && depthOf(tInfo[i]) > depth) i += 1;
    tName[i] = b;
    tValue[i] = relative;
    tInfo[i] = move | (bound << 13) | (depth << 15) | (age << 23);
  }

  // Moves of the position, per ply: the move, the points it wins and its place in the order.
  const moves = new Int32Array(DEPTH * ROOM);
  const gains = new Int32Array(DEPTH * ROOM);
  const ranks = new Int32Array(DEPTH * ROOM);
  const slotList = new Int32Array(32);
  const flipWorth = new Int32Array(8);

  /** Slots worth telling apart: of two equal tiles that uncover nothing, one is enough. */
  function listSlots() {
    let count = 0;
    const rest = pyramid[ply];
    let plain = 0;
    for (let m = open[ply]; m; m &= m - 1) {
      const s = lowest(m);
      if (!(covers[s] & rest)) {
        const bit = 1 << inSlot[s];
        if (plain & bit) continue;
        plain |= bit;
      }
      slotList[count++] = s;
    }
    return count;
  }

  /** Directions from `cell` in which a tile of `prey` can be flipped; fills `flipWorth`. */
  function targets(cell, prey) {
    let found = 0;
    for (let m = around[cell] & prey; m; m &= m - 1) {
      const n = lowest(m);
      const d = dirTo[cell * 32 + n];
      if (guard[cell] & (1 << d)) continue;
      found |= 1 << d;
      flipWorth[d] = 2 * value[n];
    }
    return found;
  }

  function generate() {
    const base = ply * ROOM;
    const mine = own[ply * 2 + turn];
    const theirs = own[ply * 2 + 1 - turn];
    const empty = full & ~(mine | theirs);
    const prey = theirs & ~castles;
    const slotCount = listSlots();
    let n = base;
    for (let e = empty; e; e &= e - 1) {
      const cell = lowest(e);
      if (!(beside[cell] & mine)) continue;
      const hit = targets(cell, prey);
      // Arrows that point nowhere useful do not tell two turns of a tile apart.
      let matter = hit;
      for (let m = around[cell] & empty; m; m &= m - 1) matter |= 1 << dirTo[cell * 32 + lowest(m)];
      for (let i = 0; i < slotCount; i++) {
        const slot = slotList[i];
        const kind = inSlot[slot];
        const list = turns[kind];
        const from = n;
        for (let r = 0; r < list.length; r++) {
          const rot = list[r];
          const arrows = lies[((kind * 8 + rot) << 5) | cell] & matter;
          let twin = false;
          for (let j = from; j < n; j++) if (ranks[j] === arrows) { twin = true; break; }
          if (twin) continue;
          let gain = worth[kind];
          for (let f = arrows & hit; f; f &= f - 1) gain += flipWorth[lowest(f)];
          moves[n] = slot | (cell << 5) | (rot << 10);
          gains[n] = gain;
          ranks[n] = arrows; // only until the next tile; the order overwrites it
          n += 1;
        }
      }
    }
    if (n === base) {
      for (let i = 0; i < slotCount; i++) { moves[n] = slotList[i] | (DISCARD << 5); gains[n] = 0; n += 1; }
    }
    return n - base;
  }

  /** Brings the best-ranked of the moves from `i` on to place `i`. */
  function pick(i, end) {
    let best = i;
    for (let j = i + 1; j < end; j++) if (ranks[j] > ranks[best]) best = j;
    if (best !== i) {
      const m = moves[i]; moves[i] = moves[best]; moves[best] = m;
      const g = gains[i]; gains[i] = gains[best]; gains[best] = g;
      const r = ranks[i]; ranks[i] = ranks[best]; ranks[best] = r;
    }
  }

  /** The most points the side to move can win with one move. */
  function bestGain() {
    const mine = own[ply * 2 + turn];
    const theirs = own[ply * 2 + 1 - turn];
    const prey = theirs & ~castles;
    let plain = 0;
    let best = 0;
    for (let m = open[ply]; m; m &= m - 1) { const w = worth[inSlot[lowest(m)]]; if (w > plain) plain = w; }
    for (let e = full & ~(mine | theirs); e; e &= e - 1) {
      const cell = lowest(e);
      if (!(beside[cell] & mine)) continue;
      if (plain > best) best = plain;
      const hit = targets(cell, prey);
      if (!hit) continue;
      const gain = strongest(cell, hit);
      if (gain > best) best = gain;
    }
    return best;
  }
  function strongest(cell, hit) {
    let best = 0;
    for (let m = open[ply]; m; m &= m - 1) {
      const kind = inSlot[lowest(m)];
      const list = turns[kind];
      for (let r = 0; r < list.length; r++) {
        let gain = worth[kind];
        for (let f = lies[((kind * 8 + list[r]) << 5) | cell] & hit; f; f &= f - 1) gain += flipWorth[lowest(f)];
        if (gain > best) best = gain;
      }
    }
    return best;
  }

  // The evaluation: the lead, and a weighted sum of what the position promises, for the side to move.
  const F = FEATURES.length;
  const late = new Float64Array(F);
  const early = new Float64Array(F);
  function setWeights(list) { list.forEach(([a, b], i) => { late[i] = a; early[i] = b; }); }
  setWeights(weights);
  const feature = new Float64Array(F);
  const top = new Int32Array(2);
  const runnerUp = new Int32Array(2);
  const room = new Int32Array(2);
  const risk = new Int32Array(2);
  const loose = new Int32Array(2);
  const ground = new Int32Array(2);

  function look() {
    let plain = 0;
    for (let m = open[ply]; m; m &= m - 1) { const w = worth[inSlot[lowest(m)]]; if (w > plain) plain = w; }
    const empty = full & ~(own[ply * 2] | own[ply * 2 + 1]);
    for (let p = 0; p < 2; p++) {
      const mine = own[ply * 2 + p];
      const other = own[ply * 2 + 1 - p];
      const prey = other & ~castles;
      let first = 0;
      let second = 0;
      let count = 0;
      let alone = 0;
      let near = 0;  // tiles the other side can lose at once
      let some = 0;  // and those open to any empty cell
      for (let e = empty; e; e &= e - 1) {
        const cell = lowest(e);
        const mayPlace = (beside[cell] & mine) !== 0;
        let hit = 0;
        for (let m = around[cell] & prey; m; m &= m - 1) {
          const n = lowest(m);
          const d = dirTo[cell * 32 + n];
          if (guard[cell] & (1 << d)) continue;
          some |= 1 << n;
          if (!mayPlace) continue;
          near |= 1 << n;
          hit |= 1 << d;
          flipWorth[d] = 2 * value[n];
        }
        if (!mayPlace) continue;
        count += 1;
        if (!(beside[cell] & other)) alone += 1;
        const gain = hit ? Math.max(plain, strongest(cell, hit)) : plain;
        if (gain > first) { second = first; first = gain; } else if (gain > second) second = gain;
      }
      top[p] = first;
      runnerUp[p] = second;
      room[p] = count;
      ground[p] = alone;
      risk[1 - p] = popcount(near) + popcount(near & rich[ply]) + popcount(near & richer[ply]);
      loose[1 - p] = popcount(some) + popcount(some & rich[ply]) + popcount(some & richer[ply]);
    }
    const me = turn;
    const them = 1 - turn;
    feature[0] = left & 1;
    feature[1] = top[me];
    feature[2] = top[them];
    feature[3] = runnerUp[me];
    feature[4] = runnerUp[them];
    feature[5] = room[me] - room[them];
    feature[6] = room[me] === 0 ? 1 : 0;
    feature[7] = room[them] === 0 ? 1 : 0;
    feature[8] = risk[me];
    feature[9] = risk[them];
    feature[10] = loose[me] - loose[them];
    feature[11] = ground[me] - ground[them];
  }
  function evaluate() {
    look();
    const phase = left / slots;
    let sum = 0;
    for (let i = 0; i < F; i++) sum += feature[i] * (late[i] + (early[i] - late[i]) * phase);
    return lead[ply] * POINT + Math.round(sum);
  }

  // Thinking stops by the clock or by a count of positions; either way through one exception.
  let nodes = 0;
  let nodeLimit = Infinity;
  let deadline = Infinity;
  function tick() {
    nodes += 1;
    if (nodes >= nodeLimit || ((nodes & 511) === 0 && performance.now() > deadline)) throw TIME_UP;
  }

  // ---- The exact end of the game -------------------------------------------------------------------------------

  /** The value with best play to the very end, for the side to move; right within the window, a bound outside it. */
  function solve(alpha, beta) {
    tick();
    const now = lead[ply] * POINT;
    if (left === 0) return now;
    if (left === 1) return now + POINT * bestGain();
    const base = ply * ROOM;
    if (left === 2) {
      const end = base + generate();
      for (let i = base; i < end; i++) ranks[i] = gains[i];
      let best = -INF;
      for (let i = base; i < end; i++) {
        pick(i, end);
        // The reply never loses points, so a move is worth its own points at most.
        const most = now + POINT * gains[i];
        if (most <= best) break;
        if (most <= alpha) return most;
        make(moves[i]);
        const got = -(lead[ply] * POINT + POINT * bestGain());
        undo();
        if (got > best) best = got;
        if (best >= beta) break;
      }
      return best;
    }

    name();
    const a = nameA;
    const b = nameB;
    const at = find(a, b);
    let tableMove = -1;
    if (at >= 0) {
      const info = tInfo[at];
      tableMove = info & 8191;
      if (depthOf(info) >= PROVEN) {
        const known = tValue[at] + now;
        const bound = (info >>> 13) & 3;
        if (bound === EXACT || (bound === AT_LEAST && known >= beta) || (bound === AT_MOST && known <= alpha)) return known;
      }
    }
    const end = base + generate();
    if (left >= 5) {
      // Worth a closer look first: what the best answer takes back, and whether the table already settles it.
      for (let i = base; i < end; i++) {
        const move = moves[i];
        make(move);
        name();
        const child = find(nameA, nameB);
        let settled = -INF;
        if (child >= 0 && depthOf(tInfo[child]) >= PROVEN && ((tInfo[child] >>> 13) & 3) !== AT_LEAST) settled = -(tValue[child] + lead[ply] * POINT);
        const back = bestGain();
        undo();
        if (settled >= beta) { keep(a, b, PROVEN + left, AT_LEAST, settled - now, move); return settled; }
        ranks[i] = move === tableMove ? 1e9 : (gains[i] - back) * 4096 + history[turn * 8192 + historyAt(move)];
      }
    } else {
      for (let i = base; i < end; i++) ranks[i] = moves[i] === tableMove ? 1e9 : gains[i] * 4096 + history[turn * 8192 + historyAt(moves[i])];
    }
    const floor = alpha;
    let best = -INF;
    let bestMove = 0;
    for (let i = base; i < end; i++) {
      pick(i, end);
      const move = moves[i];
      make(move);
      let got;
      if (i === base || beta - alpha <= 1) got = -solve(-beta, -alpha);
      else {
        got = -solve(-alpha - 1, -alpha);
        if (got > alpha && got < beta) got = -solve(-beta, -alpha);
      }
      undo();
      if (got > best) { best = got; bestMove = move; }
      if (best > alpha) alpha = best;
      if (alpha >= beta) { praise(move, left); break; }
    }
    keep(a, b, PROVEN + left, best >= beta ? AT_LEAST : best <= floor ? AT_MOST : EXACT, best - now, bestMove);
    return best;
  }

  // ---- The search ----------------------------------------------------------------------------------------------

  const SOLVED_BELOW = 4;                       // with this many tiles left the search simply solves the position
  const history = new Int32Array(2 * 8192);     // [side][kind, turn, cell]: moves that refuted something before
  const killers = new Int32Array(DEPTH * 2).fill(-1);
  const historyAt = (move) => (((inSlot[move & 31] & 31) << 8) | ((move >>> 10) << 5) | ((move >>> 5) & 31)) & 8191;
  function nudge(move, by) {
    const i = turn * 8192 + historyAt(move);
    history[i] += by - ((history[i] * Math.abs(by)) >> 12); // pulls toward the middle, so it stays within 4096
  }
  function praise(move, depth) {
    nudge(move, Math.min(1200, 40 * depth * depth));
    const k = ply * 2;
    if (killers[k] !== move) { killers[k + 1] = killers[k]; killers[k] = move; }
  }
  const less = new Uint8Array(64 * 64);         // how much less deep to look at the n-th move
  for (let d = 1; d < 64; d++) for (let n = 1; n < 64; n++) less[d * 64 + n] = Math.floor(0.4 + (Math.log(d) * Math.log(n)) / 1.8);

  function search(depth, alpha, beta) {
    if (left <= 2 || (left <= SOLVED_BELOW && depth >= left - 1)) return solve(alpha, beta);
    tick();
    const now = lead[ply] * POINT;
    if (depth <= 0) return evaluate();
    const wide = beta - alpha > 1;
    name();
    const a = nameA;
    const b = nameB;
    const at = find(a, b);
    let tableMove = -1;
    if (at >= 0) {
      const info = tInfo[at];
      const deep = depthOf(info);
      tableMove = info & 8191;
      if (deep >= PROVEN || (deep >= depth && !wide)) {
        const known = tValue[at] + now;
        const bound = (info >>> 13) & 3;
        if (bound === EXACT || (bound === AT_LEAST && known >= beta) || (bound === AT_MOST && known <= alpha)) return known;
      }
    }
    const guess = !wide && depth <= 3 ? evaluate() : 0;
    // Far ahead near the horizon: the other side will not catch up in the moves that are left to look at.
    if (!wide && depth <= 3 && guess - 260 * depth >= beta) return guess;
    // No table move means an unexplored place: a shallower look first is cheaper, and leaves a move for the next round.
    if (depth >= 4 && tableMove < 0) depth -= 1;

    const base = ply * ROOM;
    const count = generate();
    const end = base + count;
    const side = turn * 8192;
    const k = ply * 2;
    for (let i = base; i < end; i++) {
      const move = moves[i];
      ranks[i] = move === tableMove ? 1e9
        : gains[i] * 2048 + history[side + historyAt(move)] + (move === killers[k] ? 5000 : move === killers[k + 1] ? 4000 : 0);
    }
    const floor = alpha;
    let best = -INF;
    let bestMove = 0;
    for (let i = base; i < end; i++) {
      pick(i, end);
      const move = moves[i];
      const n = i - base;
      if (!wide && n > 0 && depth <= 3) {
        if (n >= 8 + 8 * depth * depth) break;
        // Even with its points and a margin on top the move does not reach the window.
        const hope = guess + POINT * gains[i] + 180 * depth;
        if (hope <= alpha) { if (hope > best) best = hope; continue; }
      }
      make(move);
      let got;
      if (n === 0) got = -search(depth - 1, -beta, -alpha);
      else {
        let cut = 0;
        if (depth >= 3 && n >= 3) {
          cut = less[Math.min(63, depth) * 64 + Math.min(63, n)];
          if (wide) cut -= 1;
          if (move === killers[k] || move === killers[k + 1]) cut -= 1;
          if (history[side + historyAt(move)] > 1500) cut -= 1;
          cut = Math.max(0, Math.min(cut, depth - 2));
        }
        got = -search(depth - 1 - cut, -alpha - 1, -alpha);
        if (cut && got > alpha) got = -search(depth - 1, -alpha - 1, -alpha);
        if (wide && got > alpha && got < beta) got = -search(depth - 1, -beta, -alpha);
      }
      undo();
      if (got > best) { best = got; bestMove = move; }
      if (best > alpha) alpha = best;
      if (alpha >= beta) {
        praise(move, depth);
        for (let j = base; j < i && j < base + 24; j++) nudge(moves[j], -Math.min(600, 15 * depth * depth));
        break;
      }
    }
    keep(a, b, depth, best >= beta ? AT_LEAST : best <= floor ? AT_MOST : EXACT, best - now, bestMove);
    return best;
  }

  // ---- The root ------------------------------------------------------------------------------------------------

  const asMove = (m) => ({ slot: m & 31, cell: ((m >>> 5) & 31) === DISCARD ? -1 : (m >>> 5) & 31, rot: m >>> 10 });

  function begin(state, { ms = Infinity, nodes: limit = Infinity } = {}) {
    load(state);
    nodes = 0;
    nodeLimit = limit;
    deadline = ms === Infinity ? Infinity : performance.now() + ms;
    age = (age + 1) & 63;
    killers.fill(-1);
    for (let i = 0; i < history.length; i++) history[i] >>= 2;
  }

  /** Runs `work` until its share of the time is gone; false if it was stopped. The position is put back either way. */
  function within(state, share, work) {
    const [untilTime, untilNodes] = [deadline, nodeLimit];
    if (deadline !== Infinity) { const t = performance.now(); deadline = t + Math.max(0, untilTime - t) * share; }
    if (nodeLimit !== Infinity) nodeLimit = nodes + Math.max(1, Math.floor((untilNodes - nodes) * share));
    try {
      work();
      return true;
    } catch (error) {
      if (error !== TIME_UP) throw error;
      load(state);
      return false;
    } finally {
      deadline = untilTime;
      nodeLimit = untilNodes;
    }
  }

  /**
   * The best move for the side to act. Give it `ms`, or `nodes` for a result that does not depend on the machine.
   * `report`, if given, is filled with the depth, the value in points, the positions seen and what was proven.
   */
  function bestMove(state, { ms, nodes: limit, report = null } = {}) {
    if (ms === undefined && limit === undefined) ms = 1000;
    begin(state, { ms, nodes: limit });
    if (!left) return null;
    const count = generate();
    const roots = Array.from({ length: count }, (_, i) => ({ move: moves[i], gain: gains[i], rank: gains[i], lost: false }));
    roots.sort((x, y) => y.rank - x.rank);
    let choice = roots[0];
    let worthNow = lead[0] * POINT;
    let depthDone = 0;
    let proven = null;
    const done = () => {
      if (report) Object.assign(report, { depth: depthDone, value: worthNow / POINT, nodes, proven });
      return asMove(choice.move);
    };
    if (count === 1) return done();

    // Looks deeper round after round; a round that is cut short still counts if it found something better.
    let depth = 1;
    const deepen = () => {
      const live = roots.filter((r) => !r.lost);
      for (; depth <= left + 6; depth++) {
        let slack = 80;
        let low = depth >= 4 ? worthNow - slack : -INF;
        let high = depth >= 4 ? worthNow + slack : INF;
        for (;;) {
          let alpha = low;
          let best = -INF;
          let winnerOf = null;
          for (let n = 0; n < live.length; n++) {
            const root = live[n];
            make(root.move);
            let got;
            if (n === 0) got = -search(depth - 1, -high, -alpha);
            else {
              const cut = depth >= 4 && n >= 6 ? Math.min(depth - 2, less[depth * 64 + Math.min(63, n)] >> 1) : 0;
              got = -search(depth - 1 - cut, -alpha - 1, -alpha);
              if (cut && got > alpha) got = -search(depth - 1, -alpha - 1, -alpha);
              if (got > alpha && got < high) got = -search(depth - 1, -high, -alpha);
            }
            undo();
            root.rank = got > alpha || n === 0 ? got : -INF;
            if (got > best) { best = got; winnerOf = root; }
            if (got > alpha) { alpha = got; choice = root; worthNow = got; }
            if (alpha >= high) break;
          }
          // The best move goes first in the next round, the others keep their order.
          live.splice(live.indexOf(winnerOf), 1);
          live.unshift(winnerOf);
          if (best <= low && low > -INF) { slack *= 3; low = slack > 2000 ? -INF : best - slack; high = Math.min(high, best + 81); continue; }
          if (best >= high && high < INF) { slack *= 3; high = slack > 2000 ? INF : best + slack; continue; }
          break;
        }
        depthDone = depth;
      }
    };

    // Proves who wins, and then by how much. The second player wins level games.
    const need = turn === 0 ? POINT : 0;
    let sure = null;
    let sureWorth = -INF;
    const prove = () => {
      const order = [choice, ...roots.filter((r) => r !== choice)];
      if (!sure) {
        for (const root of order) {
          if (root.lost) continue;
          make(root.move);
          const got = -solve(-need, -need + 1);
          undo();
          if (got >= need) { sure = root; sureWorth = got; proven = 'win'; break; }
          root.lost = true;
        }
        if (!sure) proven = 'loss';
      }
      // By how much: every move only has to show whether it beats the best so far.
      for (const root of order) {
        if (proven === 'win' && root.lost) continue;
        for (;;) {
          make(root.move);
          const got = sureWorth === -INF ? -solve(-INF, INF) : -solve(-sureWorth - 1, -sureWorth);
          undo();
          if (got <= sureWorth) break;
          sure = root;
          sureWorth = got;
        }
      }
      exact = true;
    };
    let exact = false;

    if (left <= 6) within(state, 0.2, () => { while (depth <= 4) { const stop = depth; oneRound(stop); } });
    else within(state, left <= 13 ? 0.35 : 1, deepen);
    function oneRound(d) {
      // A quick look only to order the moves for the proof.
      for (const root of roots) { make(root.move); root.rank = -search(d - 1, -INF, INF); undo(); }
      roots.sort((x, y) => y.rank - x.rank);
      choice = roots[0];
      worthNow = choice.rank;
      depthDone = d;
      depth += 1;
    }
    if (left <= 13) {
      within(state, left <= 9 ? 0.8 : 0.5, prove);
      // A lost position is played for the smallest loss, once that is fully worked out; until then the search judges better.
      if (sure && (proven === 'win' || exact)) { choice = sure; worthNow = sureWorth; }
      else {
        // Not a proven win: go on searching, without the moves that are proven to lose while others are not.
        const hopeful = roots.filter((r) => !r.lost);
        if (!hopeful.length) for (const r of roots) r.lost = false;
        else if (choice.lost) { choice = hopeful[0]; depth = Math.min(depth, 2); }
        within(state, 1, deepen);
      }
    }
    if (report) report.exact = exact;
    return done();
  }

  /** Who wins with best play from here: 0 or 1, or null when `ms` is not enough to prove it. */
  function whoWins(state, ms = 4000) {
    begin(state, { ms });
    const need = turn === 0 ? POINT : 0;
    const mover = turn;
    let answer = null;
    within(state, 1, () => { answer = solve(need - 1, need) >= need ? mover : 1 - mover; });
    return answer;
  }

  /** The final lead of the side to move with best play, in points. For positions near the end. */
  function finalLead(state) {
    begin(state);
    return solve(-INF, INF) / POINT;
  }

  return {
    bestMove,
    whoWins,
    finalLead,
    setWeights,
    /** The features of a position, for the side to move, and the lead: what the tuner learns from. */
    features(state) { load(state); look(); return { x: Array.from(feature), lead: lead[0], left }; },
    evaluate(state) { load(state); return evaluate() / POINT; },
    // For the checks in scripts/check.mjs.
    inside: { load, make, undo, name, generate, asMove, moves, gains, ROOM, state: () => ({ ply, turn, left, lead: lead[ply], own: [own[ply * 2], own[ply * 2 + 1]], open: open[ply], guard: Array.from(guard), a: nameA, b: nameB }) },
  };
}

const engines = new Map();
/** One engine per board shape, kept for the whole session. */
export function engineFor(v) {
  if (!engines.has(v)) engines.set(v, createEngine(v));
  return engines.get(v);
}
