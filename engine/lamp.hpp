// GenieLamp in C++, square board only: the same search as genielamp.js, with a neural evaluation beside the
// hand-written one. Used to make training games, to train, to play matches, and, built for WebAssembly, on the site.
#pragma once
#include <functional>
#include <thread>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace lamp {
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t; using i16 = int16_t; using i32 = int32_t;

constexpr int CELLS = 25, SLOTS = 20, POINT = 100, INF = 1000000, DISCARD = 31, ROOM = 1024, PLIES = 32, PROVEN = 100;
constexpr u32 FULL = (1u << CELLS) - 1;
constexpr int CASTLE[2] = {22, 2};
enum { EXACT = 1, AT_LEAST = 2, AT_MOST = 3 };

inline int low(u32 x) { return __builtin_ctz(x); }
inline int pop(u32 x) { return __builtin_popcount(x); }

struct Rng { // splitmix64
  u64 s; explicit Rng(u64 seed) : s(seed) {}
  u64 next() { u64 z = (s += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
  int below(int n) { return int(next() % u64(n)); }
  double unit() { return double(next() >> 11) * 0x1.0p-53; }
};

// Directions clockwise from north; the tiles in the order of the game's own list (src/engine.js, SQUARE.tiles).
constexpr int bit(int a) { return 1 << a; }
constexpr int TILE_MASK[SLOTS] = {
  1, 1, 2, 2,
  1 | 2, 1 | 4, 1 | 4, 2 | 4, 1 | 8, 2 | 8, 2 | 16, 2 | 16, 2 | 32,
  1 | 2 | 4, 1 | 4 | 8, 2 | 4 | 32, 2 | 8 | 32,
  1 | 2 | 8 | 16,
  1 | 2 | 4 | 16 | 32, 1 | 2 | 8 | 16 | 32};

struct Tables {
  int next[CELLS][8]; u8 dirTo[CELLS][CELLS]; u32 around[CELLS], beside[CELLS];
  int kinds = 0; int kindOf[SLOTS]; int kindMask[SLOTS]; int worth[SLOTS]; int turnCount[SLOTS]; int turns[SLOTS][4]; u8 lies[SLOTS][4];
  u32 coveredBy[SLOTS] = {}, covers[SLOTS] = {};
  u64 seen[CELLS][256], tile[SLOTS][SLOTS], side; u8 less[64][64];
  Tables() {
    static const int dr[8] = {-1, -1, 0, 1, 1, 1, 0, -1}, dc[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    memset(dirTo, 0, sizeof dirTo);
    for (int c = 0; c < CELLS; c++) {
      around[c] = beside[c] = 0;
      for (int d = 0; d < 8; d++) {
        int r = c / 5 + dr[d], k = c % 5 + dc[d], n = r < 0 || k < 0 || r > 4 || k > 4 ? -1 : r * 5 + k;
        next[c][d] = n;
        if (n < 0) continue;
        dirTo[c][n] = u8(d); around[c] |= 1u << n; if (!(d & 1)) beside[c] |= 1u << n;
      }
    }
    for (int t = 0; t < SLOTS; t++) {
      int k = 0; while (k < kinds && kindMask[k] != TILE_MASK[t]) k++;
      if (k == kinds) {
        kindMask[k] = TILE_MASK[t]; worth[k] = pop(u32(TILE_MASK[t])) <= 2 ? 2 : 1; turnCount[k] = 0;
        for (int r = 0; r < 4; r++) {
          int m = ((kindMask[k] << (2 * r)) | (kindMask[k] >> (8 - 2 * r))) & 255; lies[k][r] = u8(m);
          bool twin = false; for (int q = 0; q < turnCount[k]; q++) twin |= lies[k][turns[k][q]] == m;
          if (!twin) turns[k][turnCount[k]++] = r;
        }
        kinds++;
      }
      kindOf[t] = k;
    }
    const int rows[5] = {2, 3, 4, 5, 6}; int start = 0;
    for (int r = 0; r < 4; r++) { for (int i = 0; i < rows[r]; i++) for (int j = 0; j < 2; j++) { int s = start + i, c = start + rows[r] + i + j; coveredBy[s] |= 1u << c; covers[c] |= 1u << s; } start += rows[r]; }
    Rng g(20261223);
    for (auto& a : seen) for (auto& x : a) x = g.next();
    for (auto& a : tile) for (auto& x : a) x = g.next();
    side = g.next();
    memset(less, 0, sizeof less);
    for (int d = 1; d < 64; d++) for (int n = 1; n < 64; n++) less[d][n] = u8(0.4 + std::log(d) * std::log(n) / 1.8);
  }
};
inline const Tables T;

/** A position as it is stored for training. */
#pragma pack(push, 1)
struct Record { u32 own[2]; u32 rich; u32 pyramid; u8 guard[CELLS]; u8 kind[SLOTS]; u8 turn; u8 left; signed char lead; signed char rest; i16 seen; };
struct Told { Record r; u32 last[2]; }; // with the owner of every cell when the game was over
#pragma pack(pop)
static_assert(sizeof(Record) == 67);
static_assert(sizeof(Told) == 75);

// ---- What the network sees, from one player's side; the second player sees the board turned half way round. ----
//  tiles: cell, mine or theirs, with a diamond or not .......... 25*4
//  sides facing an empty cell: cell, direction, whose, guarded or not ... 25*8*4
//  empty cells: who may place there ............................ 25*3
//  pyramid: slot and kind, covered or open ..................... 20*16*2
//  what the best open tile would win on an empty cell: cell, for whom, points (1 to 8 and more) ... 25*2*8
constexpr int KINDS = 16, F_SIDE = 100, F_EMPTY = F_SIDE + 800, F_PYR = F_EMPTY + 75, F_GAIN = F_PYR + SLOTS * KINDS * 2, FEATURES = F_GAIN + 400, WORDS = (FEATURES + 63) / 64;
struct Bits { u64 w[WORDS]; void set(int i) { w[i >> 6] |= 1ull << (i & 63); } };

struct Gains { u8 best[2][CELLS]; };
/** The points the best open tile wins on every empty cell, for each player; 0 where that player may not place. */
inline void gainsOf(const u32 own[2], u32 rich, const u8* guard, u32 open, const u8* kind, Gains& g) {
  memset(&g, 0, sizeof g); u32 kinds = 0; int plain = 0;
  for (u32 m = open; m; m &= m - 1) { const int k = kind[low(m)]; kinds |= 1u << k; plain = std::max(plain, T.worth[k]); }
  const u32 castles = 1u << CASTLE[0] | 1u << CASTLE[1];
  for (u32 e = FULL & ~(own[0] | own[1]); e; e &= e - 1) {
    const int c = low(e);
    for (int p = 0; p < 2; p++) {
      if (!(T.beside[c] & own[p])) continue;
      int hit = 0, win[8], best = plain;
      for (u32 m = T.around[c] & own[1 - p] & ~castles; m; m &= m - 1) { const int n = low(m), d = T.dirTo[c][n]; if (guard[c] >> d & 1) continue; hit |= 1 << d; win[d] = 2 + 2 * (rich >> n & 1); }
      if (hit) for (u32 m = kinds; m; m &= m - 1) { const int k = low(m); for (int r = 0; r < T.turnCount[k]; r++) { int w = T.worth[k]; for (int f = T.lies[k][T.turns[k][r]] & hit; f; f &= f - 1) w += win[low(u32(f))]; best = std::max(best, w); } }
      g.best[p][c] = u8(best);
    }
  }
}
inline void see(const u32 own[2], u32 rich, const u8* guard, u32 pyramid, u32 open, const u8* kind, const Gains& gains, int me, Bits& out) {
  memset(&out, 0, sizeof out);
  const u32 empty = FULL & ~(own[0] | own[1]);
  for (int s = 0; s < 2; s++)
    for (u32 m = own[s ? 1 - me : me]; m; m &= m - 1) { int c = low(m), at = me ? 24 - c : c; out.set(at * 4 + s * 2 + ((rich >> c) & 1)); }
  for (u32 e = empty; e; e &= e - 1) {
    int c = low(e), at = me ? 24 - c : c;
    int mine = (T.beside[c] & own[me]) != 0, theirs = (T.beside[c] & own[1 - me]) != 0;
    if (mine | theirs) out.set(F_EMPTY + at * 3 + mine + 2 * theirs - 1);
    for (int s = 0; s < 2; s++) if (const int w = gains.best[s ? 1 - me : me][c]) out.set(F_GAIN + (at * 2 + s) * 8 + std::min(w, 8) - 1);
    for (u32 m = T.around[c] & ~empty & ~(1u << CASTLE[0] | 1u << CASTLE[1]); m; m &= m - 1) {
      int n = low(m), d = T.dirTo[c][n], view = me ? d ^ 4 : d, whose = (own[me] >> n) & 1 ? 0 : 1, guarded = (guard[c] >> d) & 1;
      out.set(F_SIDE + (at * 8 + view) * 4 + whose * 2 + guarded);
    }
  }
  for (u32 m = pyramid; m; m &= m - 1) { int s = low(m); out.set(F_PYR + (s * KINDS + kind[s]) * 2 + ((open >> s) & 1)); }
}
inline u32 openOf(u32 pyramid) { u32 o = 0; for (u32 m = pyramid; m; m &= m - 1) { int s = low(m); if (!(T.coveredBy[s] & pyramid)) o |= 1u << s; } return o; }

#ifndef WIDE
#define WIDE 128
#endif
constexpr int L1 = WIDE, L2 = 16, L3 = 32, BUCKETS = 5, QUANT = 512;
inline int bucketOf(int left) { return std::min(BUCKETS - 1, left / 4); }
struct Net { // the answer: points the side to move wins from here on, on top of the lead
  i16 in[FEATURES][L1]; i16 inBias[L1];
  float mid[BUCKETS][L2][2 * L1], midBias[BUCKETS][L2], out[BUCKETS][L2], outBias[BUCKETS];
  float deep[BUCKETS][L2][L3], deepBias[BUCKETS][L3], deepOut[BUCKETS][L3]; // one more small layer beside the straight way out; by input, so that it adds up in rows
  /** The file train.py writes: floats, the first layer already multiplied by QUANT and rounded into 16 bits. */
  static std::unique_ptr<Net> read(const char* path) {
    auto n = std::make_unique<Net>(); FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "no network at %s\n", path); exit(2); }
    size_t got = fread(n.get(), 1, sizeof(Net), f); bool more = fgetc(f) != EOF; fclose(f);
    if (got != sizeof(Net) || more) { fprintf(stderr, "%s is not a network of this shape\n", path); exit(2); }
    return n;
  }
};
struct Memory { Bits bits; alignas(64) i16 sum[L1]; bool ready = false; };

constexpr int HAND = 12;
constexpr int W[HAND][2] = {{92, -6}, {26, 61}, {4, 5}, {28, 41}, {-57, -4}, {14, 61}, {-81, -51}, {66, 46}, {-8, -60}, {42, 34}, {-11, 2}, {22, 64}};

typedef float Four __attribute__((vector_size(16)));
struct Report { int depth = 0; int value = 0; u64 nodes = 0; int proven = 0; bool exact = false; };

/** How boldly weak moves are dropped; `match` takes them after the network: a.net:lmcA=4,div=1.4 */
struct Knobs { double lmcA = 8, lmcB = 8, lmcD = 3, div = 1.8, fut = 180, futD = 3, rev = 260, revD = 3, cutFrom = 3, proof = 13, corr = 0; };
struct Engine {
  Knobs k; u8 less[64][64]; int need[2] = {POINT, 0}; // need: the final lead that wins, for the first and the second player
  void tune(const Knobs& to) { k = to; memset(less, 0, sizeof less); for (int d = 1; d < 64; d++) for (int n = 1; n < 64; n++) less[d][n] = u8(0.4 + std::log(d) * std::log(n) / k.div); }
  const Net* net = nullptr;
  explicit Engine(int tableBits = 18) : mask((1u << (tableBits - 1)) - 1), table(std::make_shared<std::vector<Slot>>(size_t(1) << tableBits)) { tune(Knobs{}); }
  Engine(const Engine& chief, int number) : mask(chief.mask), table(chief.table), late(number & 1) { tune(chief.k); need[0] = chief.need[0]; need[1] = chief.need[1]; setNet(chief.net); }

  // ---- The position ----
  u32 own[PLIES][2], rich[PLIES], pyramid[PLIES], open[PLIES]; u64 pyr[PLIES]; int lead[PLIES], made[PLIES];
  u8 guard[CELLS], value[CELLS], kind[SLOTS]; int ply = 0, turn = 0, left = 0;
  static constexpr u32 CASTLES = 1u << CASTLE[0] | 1u << CASTLE[1];

  void start(const u8* deal) { // deal[slot] = tile number
    Record r{}; r.own[0] = 1u << CASTLE[0]; r.own[1] = 1u << CASTLE[1]; r.pyramid = (1u << SLOTS) - 1; r.left = SLOTS;
    for (int s = 0; s < SLOTS; s++) r.kind[s] = u8(T.kindOf[deal[s]]);
    load(r);
  }
  void load(const Record& r) {
    ply = 0; turn = r.turn; left = r.left; own[0][0] = r.own[0]; own[0][1] = r.own[1]; rich[0] = r.rich; pyramid[0] = r.pyramid; open[0] = openOf(r.pyramid);
    memcpy(guard, r.guard, CELLS); memcpy(kind, r.kind, SLOTS); lead[0] = r.lead; pyr[0] = 0;
    for (int c = 0; c < CELLS; c++) value[c] = (own[0][0] | own[0][1]) >> c & 1 ? 1 + (rich[0] >> c & 1) : 0;
    for (u32 m = pyramid[0]; m; m &= m - 1) pyr[0] ^= T.tile[low(m)][kind[low(m)]];
  }
  Record save() const {
    Record r{}; r.own[0] = own[ply][0]; r.own[1] = own[ply][1]; r.rich = rich[ply]; r.pyramid = pyramid[ply]; r.turn = u8(turn); r.left = u8(left); r.lead = (signed char)lead[ply];
    u32 empty = FULL & ~(r.own[0] | r.own[1]); for (u32 e = empty; e; e &= e - 1) r.guard[low(e)] = guard[low(e)];
    memcpy(r.kind, kind, SLOTS); return r;
  }
  void make(int move) {
    const int slot = move & 31, cell = move >> 5 & 31, k = kind[slot];
    u32 mine = own[ply][turn], theirs = own[ply][1 - turn]; int gain = 0; rich[ply + 1] = rich[ply];
    if (cell != DISCARD) {
      const u32 taken = mine | theirs, prey = theirs & ~CASTLES; const int guarded = guard[cell]; u32 flips = 0; gain = T.worth[k];
      for (u32 m = T.lies[k][move >> 10]; m; m &= m - 1) {
        int d = low(m), n = T.next[cell][d]; if (n < 0) continue; u32 b = 1u << n;
        if (!(taken & b)) guard[n] |= u8(1 << (d ^ 4)); else if ((prey & b) && !(guarded >> d & 1)) { flips |= b; gain += 2 * value[n]; }
      }
      mine |= flips | 1u << cell; theirs &= ~flips; value[cell] = u8(T.worth[k]); if (T.worth[k] > 1) rich[ply + 1] |= 1u << cell;
    }
    own[ply + 1][turn] = mine; own[ply + 1][1 - turn] = theirs;
    const u32 rest = pyramid[ply] & ~(1u << slot); u32 free = open[ply] & ~(1u << slot);
    for (u32 m = T.covers[slot] & rest; m; m &= m - 1) if (!(T.coveredBy[low(m)] & rest)) free |= 1u << low(m);
    pyramid[ply + 1] = rest; open[ply + 1] = free; pyr[ply + 1] = pyr[ply] ^ T.tile[slot][k]; lead[ply + 1] = -(lead[ply] + gain); made[ply] = move;
    ply++; turn ^= 1; left--;
  }
  void undo() {
    ply--; turn ^= 1; left++; const int move = made[ply], cell = move >> 5 & 31; if (cell == DISCARD) return;
    const u32 taken = own[ply][0] | own[ply][1];
    for (u32 m = T.lies[kind[move & 31]][move >> 10]; m; m &= m - 1) { int d = low(m), n = T.next[cell][d]; if (n >= 0 && !(taken >> n & 1)) guard[n] &= u8(~(1 << (d ^ 4))); }
  }
  u64 name() const {
    u64 h = pyr[ply] ^ (turn ? T.side : 0); u32 alive = 0;
    for (u32 m = FULL & ~(own[ply][0] | own[ply][1]); m; m &= m - 1) { int c = low(m); alive |= T.around[c]; h ^= T.seen[c][guard[c]]; }
    h = (h ^ (own[ply][0] & alive)) * 0x9fb21c651e98df25ull; h ^= h >> 32; h = (h ^ (rich[ply] & alive)) * 0xd6e8feb86659fd93ull; return h ^ (h >> 32);
  }

  // ---- The table ----
  struct Entry { u32 name = 0; i32 value = 0; u32 info = 0; };
  // Several engines may share one table without locks: the check is mixed with the rest, so an entry two of them wrote at once fits no position.
  struct Slot { std::atomic<u32> check{0}; std::atomic<i32> value{0}; std::atomic<u32> info{0};
    Entry read() const { Entry e; e.value = value.load(std::memory_order_relaxed); e.info = info.load(std::memory_order_relaxed); e.name = check.load(std::memory_order_relaxed) ^ u32(e.value) ^ e.info; return e; }
    void write(const Entry& e) { check.store(e.name ^ u32(e.value) ^ e.info, std::memory_order_relaxed); value.store(e.value, std::memory_order_relaxed); info.store(e.info, std::memory_order_relaxed); } };
  u32 mask; std::shared_ptr<std::vector<Slot>> table; u32 age = 0; int late = 0; const std::atomic<bool>* halt = nullptr; Entry found;
  static int depthOf(u32 info) { return info >> 15 & 255; }
  const Entry* find(u64 h) { const Slot* e = &(*table)[size_t(u32(h) & mask) * 2]; const u32 b = u32(h >> 32); for (int i = 0; i < 2; i++) { found = e[i].read(); if (found.info && found.name == b) return &found; } return nullptr; }
  void keep(u64 h, int depth, int bound, int relative, int move) {
    Slot* to = &(*table)[size_t(u32(h) & mask) * 2]; const u32 b = u32(h >> 32); const Entry one = to[0].read(), two = to[1].read();
    if (one.info && one.name == b) { if (depth < PROVEN && depthOf(one.info) >= PROVEN) return; }
    else if (two.info && two.name == b) { if (depth < PROVEN && depthOf(two.info) >= PROVEN) return; to++; }
    else if (one.info && one.info >> 23 == age && depthOf(one.info) > depth) to++;
    to->write({b, relative, u32(move) | u32(bound) << 13 | u32(depth) << 15 | age << 23});
  }
  static bool settles(int bound, int known, int alpha, int beta) { return bound == EXACT || (bound == AT_LEAST && known >= beta) || (bound == AT_MOST && known <= alpha); }
  void forget() { for (auto& e : *table) e.write(Entry{}); }

  // ---- Moves ----
  i32 moves[PLIES * ROOM], gains[PLIES * ROOM], ranks[PLIES * ROOM]; int flipWorth[8];
  int targets(int cell, u32 prey) { int found = 0; for (u32 m = T.around[cell] & prey; m; m &= m - 1) { int n = low(m), d = T.dirTo[cell][n]; if (guard[cell] >> d & 1) continue; found |= 1 << d; flipWorth[d] = 2 * value[n]; } return found; }
  int generate() {
    const int base = ply * ROOM; int n = base, list[SLOTS], count = 0; const u32 mine = own[ply][turn], theirs = own[ply][1 - turn], empty = FULL & ~(mine | theirs), prey = theirs & ~CASTLES; u32 plain = 0;
    for (u32 m = open[ply]; m; m &= m - 1) { int s = low(m); if (!(T.covers[s] & pyramid[ply])) { if (plain >> kind[s] & 1) continue; plain |= 1u << kind[s]; } list[count++] = s; }
    for (u32 e = empty; e; e &= e - 1) {
      int cell = low(e); if (!(T.beside[cell] & mine)) continue;
      const int hit = targets(cell, prey); int matter = hit; for (u32 m = T.around[cell] & empty; m; m &= m - 1) matter |= 1 << T.dirTo[cell][low(m)];
      for (int i = 0; i < count; i++) {
        const int slot = list[i], k = kind[slot], from = n;
        for (int r = 0; r < T.turnCount[k]; r++) {
          const int rot = T.turns[k][r], arrows = T.lies[k][rot] & matter; bool twin = false;
          for (int j = from; j < n; j++) if (ranks[j] == arrows) { twin = true; break; }
          if (twin) continue;
          int gain = T.worth[k]; for (int f = arrows & hit; f; f &= f - 1) gain += flipWorth[low(u32(f))];
          moves[n] = slot | cell << 5 | rot << 10; gains[n] = gain; ranks[n] = arrows; n++;
        }
      }
    }
    if (n == base) for (int i = 0; i < count; i++) { moves[n] = list[i] | DISCARD << 5; gains[n] = 0; n++; }
    return n - base;
  }
  void pick(int i, int end) { int b = i; for (int j = i + 1; j < end; j++) if (ranks[j] > ranks[b]) b = j; if (b != i) { std::swap(moves[i], moves[b]); std::swap(gains[i], gains[b]); std::swap(ranks[i], ranks[b]); } }
  int plainWorth() const { int p = 0; for (u32 m = open[ply]; m; m &= m - 1) p = std::max(p, T.worth[kind[low(m)]]); return p; }
  int strongest(int, int hit) const {
    int best = 0; u32 done = 0;
    for (u32 m = open[ply]; m; m &= m - 1) { int k = kind[low(m)]; if (done >> k & 1) continue; done |= 1u << k; for (int r = 0; r < T.turnCount[k]; r++) { int g = T.worth[k]; for (int f = T.lies[k][T.turns[k][r]] & hit; f; f &= f - 1) g += flipWorth[low(u32(f))]; best = std::max(best, g); } }
    return best;
  }
  int bestGain() {
    const u32 mine = own[ply][turn], theirs = own[ply][1 - turn], prey = theirs & ~CASTLES; const int plain = plainWorth(); int best = 0;
    for (u32 e = FULL & ~(mine | theirs); e; e &= e - 1) { int c = low(e); if (!(T.beside[c] & mine)) continue; best = std::max(best, plain); int hit = targets(c, prey); if (hit) best = std::max(best, strongest(c, hit)); }
    return best;
  }

  // ---- Evaluation ----
  Memory memory[PLIES][2];
  int judge() { return lead[ply] * POINT + (net ? neural() : byHand()); }
  int byHand() {
    const int plain = plainWorth(); const u32 empty = FULL & ~(own[ply][0] | own[ply][1]); int top[2], up[2], room[2], risk[2], loose[2], ground[2];
    for (int p = 0; p < 2; p++) {
      const u32 mine = own[ply][p], other = own[ply][1 - p], prey = other & ~CASTLES; int first = 0, second = 0, count = 0, alone = 0; u32 near = 0, some = 0;
      for (u32 e = empty; e; e &= e - 1) {
        const int cell = low(e); const bool may = T.beside[cell] & mine; const int hit = targets(cell, prey); u32 at = 0;
        for (int f = hit; f; f &= f - 1) at |= 1u << T.next[cell][low(u32(f))];
        some |= at; if (!may) continue; near |= at; count++; if (!(T.beside[cell] & other)) alone++;
        const int gain = hit ? std::max(plain, strongest(cell, hit)) : plain; if (gain > first) { second = first; first = gain; } else if (gain > second) second = gain;
      }
      top[p] = first; up[p] = second; room[p] = count; ground[p] = alone; risk[1 - p] = pop(near) + pop(near & rich[ply]); loose[1 - p] = pop(some) + pop(some & rich[ply]);
    }
    const int me = turn, it = 1 - turn;
    const int x[HAND] = {left & 1, top[me], top[it], up[me], up[it], room[me] - room[it], room[me] == 0, room[it] == 0, risk[me], risk[it], loose[me] - loose[it], ground[me] - ground[it]};
    int late = 0, early = 0; for (int i = 0; i < HAND; i++) { late += x[i] * W[i][0]; early += x[i] * W[i][1]; }
    return (late * (SLOTS - left) + early * left) / SLOTS;
  }
  // Values by name: about a quarter of the positions come back by another order of moves.
  struct Known { u32 name = 0; i32 value = 0; }; std::vector<Known> known = std::vector<Known>(1 << 16);
  int neural() {
    const u64 h = name(); Known& k = known[h & 0xffff]; const u32 id = u32(h >> 32) | 1;
    if (k.name != id) k = {id, valued()};
    return k.value;
  }
  int valued() {
    // Each ply remembers the last position it valued and its first layer; only what differs from it is worked out.
    Gains gains; if (useGains) gainsOf(own[ply], rich[ply], guard, open[ply], kind, gains); else memset(&gains, 0, sizeof gains);
    for (int p = 0; p < 2; p++) {
      Memory& m = memory[ply][p]; Bits now; see(own[ply], rich[ply], guard, pyramid[ply], open[ply], kind, gains, p, now);
      if (!m.ready) { memcpy(m.sum, net->inBias, sizeof m.sum); memset(&m.bits, 0, sizeof m.bits); m.ready = true; }
      const i16 *in[256], *out[256]; int ins = 0, outs = 0;
      for (int w = 0; w < WORDS; w++)
        for (u64 diff = now.w[w] ^ m.bits.w[w]; diff; diff &= diff - 1) { const int b = __builtin_ctzll(diff); const i16* row = net->in[w * 64 + b]; if (now.w[w] >> b & 1) in[ins++] = row; else out[outs++] = row; }
      // A strip of the layer at a time stays in registers while all the rows go over it.
      for (int at = 0; at < used; at += 64) {
        i16 strip[64]; memcpy(strip, m.sum + at, sizeof strip); int n = 0;
        for (; n < ins && n < outs; n++) { const i16 *a = in[n] + at, *b = out[n] + at; for (int i = 0; i < 64; i++) strip[i] = i16(strip[i] + a[i] - b[i]); }
        for (int j = n; j < ins; j++) { const i16* a = in[j] + at; for (int i = 0; i < 64; i++) strip[i] = i16(strip[i] + a[i]); }
        for (int j = n; j < outs; j++) { const i16* b = out[j] + at; for (int i = 0; i < 64; i++) strip[i] = i16(strip[i] - b[i]); }
        memcpy(m.sum + at, strip, sizeof strip);
      }
      m.bits = now;
    }
    alignas(64) float x[2 * L1]; const int wide = used;
    for (int s = 0; s < 2; s++) { const i16* a = memory[ply][s ? 1 - turn : turn].sum; for (int i = 0; i < wide; i++) x[s * L1 + i] = float(std::min<i16>(QUANT, std::max<i16>(0, a[i]))) * (1.0f / QUANT); }
    const int b = bucketOf(left); float y = net->outBias[b], mid[L2];
    for (int o = 0; o < L2; o++) {
      // Eight sums of four side by side, so that none waits for the one before; written out because compilers miss it.
      const float* w = net->mid[b][o]; Four sum[8] = {};
      for (int side = 0; side < 2 * L1; side += L1) for (int i = side; i < side + wide; i += 32) for (int j = 0; j < 8; j++) { Four p, q; memcpy(&p, w + i + 4 * j, 16); memcpy(&q, x + i + 4 * j, 16); sum[j] += p * q; }
      const Four all = ((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7]));
      const float s = net->midBias[b][o] + ((all[0] + all[1]) + (all[2] + all[3]));
      mid[o] = std::min(1.0f, std::max(0.0f, s)); y += net->out[b][o] * mid[o];
    }
    if (useDeep) {
      alignas(64) float z[L3]; memcpy(z, net->deepBias[b], sizeof z);
      for (int o = 0; o < L2; o++) for (int i = 0; i < L3; i++) z[i] += mid[o] * net->deep[b][o][i];
      for (int i = 0; i < L3; i++) y += net->deepOut[b][i] * std::min(1.0f, std::max(0.0f, z[i]));
    }
    return int(std::lround(std::max(-60.0f, std::min(60.0f, y)) * POINT));
  }
  int used = L1; // a narrower network, widened with zeros, costs only what it is
  bool useDeep = true;
  bool useGains = true; // a network that learned without this input has zeros there: do not spend time on it
  void setNet(const Net* n) { net = n; std::fill(known.begin(), known.end(), Known{}); used = 64; if (n) for (int f = 0; f < FEATURES; f++) for (int i = used; i < L1; i++) if (n->in[f][i]) used = i / 64 * 64 + 64;
    useDeep = false; if (n) for (auto& a : n->deepOut) for (float f : a) useDeep |= f != 0;
    useGains = false; if (n) for (int f = F_GAIN; f < FEATURES; f++) for (int i = 0; i < L1; i++) useGains |= n->in[f][i] != 0; for (auto& a : memory) for (auto& m : a) m.ready = false; }

  // ---- Thinking ----
  u64 nodes = 0, nodeLimit = ~0ull; double deadline = 1e300;
  static double clock() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  bool stopped = false; // set instead of throwing: WebAssembly builds go without exceptions
  bool tick() { nodes++; if (nodes >= nodeLimit || ((nodes & 255) == 0 && (clock() > deadline || (halt && halt->load(std::memory_order_relaxed))))) stopped = true; return stopped; }
  i32 history[2][8192] = {}; int killers[PLIES][2];
  int at(int move) const { return kind[move & 31] << 8 | (move >> 10) << 5 | (move >> 5 & 31); }
  void nudge(int move, int by) { i32& h = history[turn][at(move)]; h += by - (h * std::abs(by) >> 12); }
  void praise(int move, int depth) { nudge(move, std::min(1200, 40 * depth * depth)); if (killers[ply][0] != move) { killers[ply][1] = killers[ply][0]; killers[ply][0] = move; } }

  int solve(int alpha, int beta) { // once `stopped`, values mean nothing and every caller returns
    if (tick()) return 0;
    const int now = lead[ply] * POINT; if (left == 0) return now; if (left == 1) return now + POINT * bestGain();
    const int base = ply * ROOM;
    if (left == 2) {
      const int end = base + generate(); int best = -INF; for (int i = base; i < end; i++) ranks[i] = gains[i];
      for (int i = base; i < end; i++) { pick(i, end); const int most = now + POINT * gains[i]; if (most <= best) break; if (most <= alpha) return most; make(moves[i]); const int got = -(lead[ply] + bestGain()) * POINT; undo(); best = std::max(best, got); if (best >= beta) break; }
      return best;
    }
    const u64 h = name(); int tableMove = -1;
    if (const Entry* e = find(h)) { tableMove = e->info & 8191; if (depthOf(e->info) >= PROVEN && settles(e->info >> 13 & 3, e->value + now, alpha, beta)) return e->value + now; }
    const int end = base + generate();
    for (int i = base; i < end; i++) {
      const int move = moves[i]; int back = 0;
      if (left >= 5) {
        make(move); const Entry* c = find(name()); int settled = -INF; if (c && depthOf(c->info) >= PROVEN && (c->info >> 13 & 3) != AT_LEAST) settled = -(c->value + lead[ply] * POINT);
        back = bestGain(); undo(); if (settled >= beta) { keep(h, PROVEN + left, AT_LEAST, settled - now, move); return settled; }
      }
      ranks[i] = move == tableMove ? 1000000000 : (gains[i] - back) * 4096 + history[turn][at(move)];
    }
    const int floor = alpha; int best = -INF, bestMove = 0;
    for (int i = base; i < end; i++) {
      pick(i, end); const int move = moves[i]; int got; make(move);
      if (i == base || beta - alpha <= 1) got = -solve(-beta, -alpha); else { got = -solve(-alpha - 1, -alpha); if (!stopped && got > alpha && got < beta) got = -solve(-beta, -alpha); }
      undo(); if (stopped) return 0;
      if (got > best) { best = got; bestMove = move; } alpha = std::max(alpha, best); if (alpha >= beta) { praise(move, left); break; }
    }
    keep(h, PROVEN + left, best >= beta ? AT_LEAST : best <= floor ? AT_MOST : EXACT, best - now, bestMove); return best;
  }

  // How far the search ended up from the valuation, remembered by board and by pyramid: the next valuation of a like position is moved by it.
  i32 missBoard[2][4096] = {}, missPyramid[2][4096] = {};
  static size_t slotOf(u64 x) { return size_t(x * 0x9E3779B97F4A7C15ull >> 52); }
  i32& boardMiss() { return missBoard[turn][slotOf(u64(own[ply][0]) << 25 | own[ply][1])]; }
  i32& pyramidMiss() { return missPyramid[turn][slotOf(pyr[ply])]; }
  int judged() { const int v = judge(); return k.corr > 0 ? v + int(k.corr * (boardMiss() + pyramidMiss()) / 256) : v; }
  void learn(int miss, int depth) { // kept in 1/256 of a hundredth of a point; deeper searches weigh more
    miss = std::max(-300, std::min(300, miss)) * 256; const int w = std::min(depth + 1, 12);
    for (i32* m : {&boardMiss(), &pyramidMiss()}) *m += (miss - *m) / 128 * w;
  }

  int search(int depth, int alpha, int beta) {
    if (left <= 2 || (left <= 4 && depth >= left - 1)) return solve(alpha, beta);
    if (tick()) return 0;
    if (depth <= 0) return judged();
    const int now = lead[ply] * POINT; const bool wide = beta - alpha > 1; const u64 h = name(); int tableMove = -1;
    if (const Entry* e = find(h)) { const int deep = depthOf(e->info); tableMove = e->info & 8191; if ((deep >= PROVEN || (deep >= depth && !wide)) && settles(e->info >> 13 & 3, e->value + now, alpha, beta)) return e->value + now; }
    const int guess = k.corr > 0 || (!wide && depth <= std::max(k.futD, k.revD)) ? judged() : 0;
    if (!wide && depth <= k.revD && guess - k.rev * depth >= beta) return guess;
    if (depth >= 4 && tableMove < 0) depth--;
    const int base = ply * ROOM, end = base + generate(); const int k0 = killers[ply][0], k1 = killers[ply][1];
    for (int i = base; i < end; i++) { const int m = moves[i]; ranks[i] = m == tableMove ? 1000000000 : gains[i] * 2048 + history[turn][at(m)] + (m == k0 ? 5000 : m == k1 ? 4000 : 0); }
    const int floor = alpha; int best = -INF, bestMove = 0;
    for (int i = base; i < end; i++) {
      pick(i, end); const int move = moves[i], n = i - base;
      if (!wide && n > 0 && depth <= k.lmcD && n >= k.lmcA + k.lmcB * depth * depth) break;
      if (!wide && n > 0 && depth <= k.futD) { const int hope = guess + POINT * gains[i] + int(k.fut * depth); if (hope <= alpha) { best = std::max(best, hope); continue; } }
      int cut = 0;
      if (n >= k.cutFrom && depth >= 3) { cut = less[std::min(63, depth)][std::min(63, n)] - wide - (move == killers[ply][0] || move == killers[ply][1]) - (history[turn][at(move)] > 1500); cut = std::max(0, std::min(cut, depth - 2)); }
      make(move); int got;
      if (n == 0) got = -search(depth - 1, -beta, -alpha);
      else { got = -search(depth - 1 - cut, -alpha - 1, -alpha); if (!stopped && cut && got > alpha) got = -search(depth - 1, -alpha - 1, -alpha); if (!stopped && wide && got > alpha && got < beta) got = -search(depth - 1, -beta, -alpha); }
      undo(); if (stopped) return 0;
      if (got > best) { best = got; bestMove = move; } alpha = std::max(alpha, best);
      if (alpha >= beta) { praise(move, depth); for (int j = base; j < i && j < base + 24; j++) nudge(moves[j], -std::min(600, 15 * depth * depth)); break; }
    }
    if (k.corr > 0 && !(best >= beta && best <= guess) && !(best <= floor && best >= guess)) learn(best - judge(), depth); // against the plain valuation, not the moved one
    keep(h, depth, best >= beta ? AT_LEAST : best <= floor ? AT_MOST : EXACT, best - now, bestMove); return best;
  }

  struct Root { int move, rank; bool lost; };
  std::function<void(int depth, int move, int value, bool sure)> tell; // told after every finished depth, for analysis
  std::vector<Root> roots; int choice, worthNow, depthDone, depthNext;
  template <class F> void within(double share, F work) {
    const double t0 = deadline; const u64 n0 = nodeLimit;
    if (deadline < 1e299) { double t = clock(); deadline = t + std::max(0.0, t0 - t) * share; }
    if (nodeLimit != ~0ull) nodeLimit = nodes + std::max<u64>(1, u64(double(n0 > nodes ? n0 - nodes : 0) * share));
    stopped = false; work(); stopped = false; deadline = t0; nodeLimit = n0;
  }
  void deepen() {
    std::vector<Root> alive; for (auto& r : roots) if (!r.lost) alive.push_back(r);
    std::stable_partition(alive.begin(), alive.end(), [&](const Root& r) { return r.move == choice; });
    for (; depthNext <= left + 6; depthNext++) {
      const int depth = depthNext; int slack = 80, lo = depth >= 4 ? worthNow - slack : -INF, hi = depth >= 4 ? worthNow + slack : INF;
      for (;;) {
        int alpha = lo, best = -INF; size_t top = 0;
        for (size_t n = 0; n < alive.size(); n++) {
          make(alive[n].move); int got;
          if (n == 0) got = -search(depth - 1, -hi, -alpha);
          else { const int cut = depth >= 4 && n >= 6 ? std::min(depth - 2, less[depth][std::min<size_t>(63, n)] >> 1) : 0; got = -search(depth - 1 - cut, -alpha - 1, -alpha); if (!stopped && cut && got > alpha) got = -search(depth - 1, -alpha - 1, -alpha); if (!stopped && got > alpha && got < hi) got = -search(depth - 1, -hi, -alpha); }
          undo(); if (stopped) return;
          if (got > best) { best = got; top = n; } if (got > alpha) { alpha = got; choice = alive[n].move; worthNow = got; } if (alpha >= hi) break;
        }
        std::rotate(alive.begin(), alive.begin() + top, alive.begin() + top + 1);
        if (best <= lo && lo > -INF) { slack *= 3; lo = slack > 2000 ? -INF : best - slack; hi = std::min(hi, best + 81); continue; }
        if (best >= hi && hi < INF) { slack *= 3; hi = slack > 2000 ? INF : best + slack; continue; }
        break;
      }
      depthDone = depth; if (tell) tell(depth, choice, worthNow, false);
    }
  }
  /** The best move here; 13 bits: slot, cell << 5, turn << 10. Stops by `ms` or by `limit` positions. */
  int bestMove(double ms, u64 limit, Report* report = nullptr) {
    nodes = 0; nodeLimit = limit ? limit : ~0ull; deadline = ms > 0 ? clock() + ms : 1e300; age = (age + 1) & 63; stopped = false;
    for (auto& k : killers) k[0] = k[1] = -1; for (auto& s : history) for (auto& h : s) h >>= 2;
    const int count = generate(), base = ply * ROOM; roots.clear(); for (int i = 0; i < count; i++) roots.push_back({moves[base + i], gains[base + i], false});
    std::stable_sort(roots.begin(), roots.end(), [](const Root& a, const Root& b) { return a.rank > b.rank; });
    choice = roots[0].move; worthNow = lead[ply] * POINT; depthDone = 0; depthNext = 1 + late; int proven = 0, sure = -1, sureWorth = -INF; bool exact = false;
    if (count > 1) {
      bool ending = left <= k.proof; within(left <= 6 ? 0.2 : ending ? 0.35 : 1, [&] { deepen(); });
      // Every depth done and time left, as in a long analysis: go on to try everything to the end.
      if (!ending && depthNext > left + 6 && clock() < deadline && nodes < nodeLimit && !(halt && *halt)) ending = true;
      if (ending) {
        const int need = this->need[turn];
        within(left <= 9 ? 0.8 : 0.5, [&] {
          std::stable_partition(roots.begin(), roots.end(), [&](const Root& r) { return r.move == choice; });
          for (auto& r : roots) { make(r.move); int got = -solve(-need, -need + 1); undo(); if (stopped) return; if (got >= need) { sure = r.move; sureWorth = got; proven = 1; break; } r.lost = true; }
          if (sure < 0) proven = -1;
          for (auto& r : roots) { if (proven == 1 && r.lost) continue; for (;;) { make(r.move); int got = sureWorth == -INF ? -solve(-INF, INF) : -solve(-sureWorth - 1, -sureWorth); undo(); if (stopped) return; if (got <= sureWorth) break; sure = r.move; sureWorth = got; } }
          exact = true; if (tell && sure >= 0) tell(left, sure, sureWorth, true);
        });
        if (sure >= 0 && (proven == 1 || exact)) { choice = sure; worthNow = sureWorth; }
        else {
          bool hope = false; for (auto& r : roots) hope |= !r.lost;
          if (!hope) for (auto& r : roots) r.lost = false;
          else for (auto& r : roots) if (r.move == choice && r.lost) { for (auto& q : roots) if (!q.lost) { choice = q.move; break; } depthNext = std::min(depthNext, 2); break; }
          within(1, [&] { deepen(); });
        }
      }
    }
    if (report) *report = {depthDone, worthNow, nodes, proven, exact};
    return choice;
  }
};

/** Several cores on one position. The helpers think about the same thing half a step apart and leave what they find in the shared table; the first one answers. */
struct Crew {
  std::unique_ptr<Engine> chief; std::vector<std::unique_ptr<Engine>> helpers;
  Crew(int cores, int tableBits, const Net* net) : chief(std::make_unique<Engine>(tableBits)) { chief->setNet(net); for (int i = 1; i < cores; i++) helpers.push_back(std::make_unique<Engine>(*chief, i)); }
  void tune(const Knobs& k, const int need[2]) { chief->tune(k); chief->need[0] = need[0]; chief->need[1] = need[1]; for (auto& h : helpers) { h->tune(k); h->need[0] = need[0]; h->need[1] = need[1]; } }
  int bestMove(const Record& at, double ms, u64 limit, Report* report = nullptr) {
    std::atomic<bool> over{false}; std::vector<std::thread> pool; Report mine;
    for (auto& h : helpers) pool.emplace_back([&, e = h.get()] { e->load(at); e->halt = &over; e->bestMove(ms, 0); e->halt = nullptr; });
    chief->load(at); const int move = chief->bestMove(ms, limit, &mine); over = true; for (auto& t : pool) t.join();
    for (auto& h : helpers) mine.nodes += h->nodes;
    if (report) *report = mine; return move;
  }
};

/** The final lead with best play by trying everything: only for checks near the end. */
inline int brute(Engine& e) { if (!e.left) return e.lead[e.ply]; int best = -999, n = e.generate(), b = e.ply * ROOM; for (int i = 0; i < n; i++) { e.make(e.moves[b + i]); best = std::max(best, -brute(e)); e.undo(); } return best; }
}  // namespace lamp
