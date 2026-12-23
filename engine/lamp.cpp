// lamp check [games]
// lamp play OUT SECONDS NODES THREADS SEED [NET]      training games for so long, with a line of progress every 5 s
// lamp match NET_A|hand NET_B|hand PAIRS MS THREADS SEED [KOMI]   KOMI points go to the second player before comparing
#include "lamp.hpp"
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
using namespace lamp;

static void deal(Rng& g, u8* d) { for (int i = 0; i < SLOTS; i++) d[i] = u8(i); for (int i = SLOTS - 1; i > 0; i--) std::swap(d[i], d[g.below(i + 1)]); }
static std::unique_ptr<Net> netOf(const std::string& s) { return s == "hand" ? nullptr : Net::read(s.c_str()); }

static int check(int games) {
  auto e = std::make_unique<Engine>(16); auto p = std::make_unique<Engine>(14); Rng g(7); int seen = 0, solved = 0;
  auto net = std::make_unique<Net>(); for (auto& r : net->in) for (auto& x : r) x = i16(g.below(81) - 40); for (auto& x : net->inBias) x = i16(g.below(200));
  for (int b = 0; b < BUCKETS; b++) { net->outBias[b] = 0; for (int o = 0; o < L2; o++) { net->midBias[b][o] = 0.3f; net->out[b][o] = float(g.unit() * 8 - 4); for (auto& x : net->mid[b][o]) x = float(g.unit() * 0.1 - 0.05); } }
  e->setNet(net.get());
  for (int i = 0; i < games; i++) {
    u8 d[SLOTS]; deal(g, d); e->start(d);
    while (e->left) {
      Record r = e->save(); int inc = e->valued(); p->setNet(net.get()); p->load(r); int fresh = p->valued(); seen++;
      if (inc != fresh) { printf("incremental %d, fresh %d\n", inc, fresh); return 1; }
      if (p->name() != e->name()) { puts("names differ after load"); return 1; }
      if (e->left <= 3) { int truth = brute(*e); int move = p->bestMove(0, 2000000); p->make(move); int got = -brute(*p); solved++; if (got != truth) { printf("best move leads to %d, best is %d\n", got, truth); return 1; } }
      int n = e->generate(), m = e->moves[e->ply * ROOM + g.below(n)]; u32 a0 = e->own[e->ply][0]; int l0 = e->lead[e->ply]; Record was = e->save();
      e->make(m); e->undo(); Record is = e->save(); if (memcmp(&was, &is, sizeof was) || a0 != e->own[e->ply][0] || l0 != e->lead[e->ply]) { puts("undo"); return 1; }
      e->make(m);
    }
  }
  printf("%d positions agree, %d endings solved right, %d features, %zu bytes of network\n", seen, solved, FEATURES, sizeof(Net)); return 0;
}

static int play(const char* path, double seconds, u64 nodes, int threads, u64 seed, const std::string& netPath) {
  auto net = netOf(netPath); FILE* out = fopen(path, "wb"); if (!out) return 2; std::mutex lock; std::atomic<int> next{0}, done{0}, sure{0}, opener{0}; std::atomic<u64> rows{0}; const double t0 = Engine::clock(); bool bad = false;
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++) pool.emplace_back([&] {
    auto e = std::make_unique<Engine>(17); e->setNet(net.get()); std::vector<Told> store;
    for (int i; Engine::clock() - t0 < seconds * 1000;) {
      i = next++;
      Rng g(seed * 1000003ull + u64(i)); u8 d[SLOTS]; deal(g, d); e->start(d); std::vector<Record> mine; bool known = false;
      const int wild = g.below(7); // the first moves are partly random, for variety
      while (e->left) {
        const bool stray = !known && (SLOTS - e->left < wild ? g.unit() < 0.75 : e->left > 6 && g.unit() < 0.04);
        Report r; int move;
        if (stray) { const int n = e->generate(); move = e->moves[e->ply * ROOM + g.below(n)]; mine.clear(); } // results only speak for positions after the last stray
        else {
          Record now = e->save(); move = e->bestMove(0, nodes, &r); now.seen = i16(std::max(-32000, std::min(32000, r.value - now.lead * POINT)));
          if (now.left >= 3 && !known) mine.push_back(now);
          if (r.exact && !known) { // the result is known; the rest is only played to see who ends up with which cell
            const int end = r.value / POINT, who = now.turn;
            for (auto& x : mine) x.rest = (signed char)((x.turn == who ? end : -end) - x.lead);
            sure++; opener += (who == 0 ? end : -end) > 0; known = true;
          }
        }
        e->make(move); Record at = e->save(); e->load(at);
        if (!e->left && !known) for (auto& x : mine) x.rest = (signed char)((x.turn == e->turn ? e->lead[0] : -e->lead[0]) - x.lead);
      }
      done++; for (auto& x : mine) store.push_back({x, {e->own[0][0], e->own[0][1]}});
      if (store.size() > 20000) { std::lock_guard<std::mutex> l(lock); bad |= fwrite(store.data(), sizeof(Told), store.size(), out) != store.size(); rows += store.size(); store.clear(); }
    }
    std::lock_guard<std::mutex> l(lock); bad |= fwrite(store.data(), sizeof(Told), store.size(), out) != store.size(); rows += store.size();
  });
  pool.emplace_back([&] { for (double say = t0 + 5000; Engine::clock() - t0 < seconds * 1000;) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); if (Engine::clock() > say) { printf("%d games, %.0f s\n", done.load(), (Engine::clock() - t0) / 1000); fflush(stdout); say += 5000; } } });
  for (auto& t : pool) t.join();
  if (fclose(out) || bad) { fprintf(stderr, "the games could not be written: disk full?\n"); return 3; } double s = (Engine::clock() - t0) / 1000;
  printf("%d games, %llu positions, %.1f s, %.0f games/s, solved to the end %.1f%%, first player wins %.1f%% of those\n", done.load(), (unsigned long long)rows.load(), s, done / s, 100.0 * sure / std::max(1, done.load()), 100.0 * opener / std::max(1, sure.load())); return 0;
}

/** Plays recorded games on from their last position, to add who ends up with which cell. */
static int finish(const char* from, const char* to, const std::string& netPath, int threads, u64 nodes) {
  FILE* f = fopen(from, "rb"); if (!f) return 2; fseek(f, 0, SEEK_END); const size_t n = size_t(ftell(f)) / sizeof(Record); rewind(f);
  std::vector<Record> in(n); if (fread(in.data(), sizeof(Record), n, f) != n) return 3; fclose(f);
  std::vector<size_t> begin; for (size_t i = 0; i < n; i++) if (!i || in[i].left != in[i - 1].left - 1 || memcmp(in[i].kind, in[i - 1].kind, SLOTS)) begin.push_back(i); const size_t games = begin.size(); begin.push_back(n);
  std::vector<Told> out(n); auto net = netOf(netPath); std::atomic<size_t> next{0}, wrong{0}; std::vector<std::thread> pool; const double t0 = Engine::clock();
  for (int t = 0; t < threads; t++) pool.emplace_back([&, t] {
    auto e = std::make_unique<Engine>(17); e->setNet(net.get());
    for (size_t g; (g = next++) < games;) {
      const Record& z = in[begin[g + 1] - 1]; e->load(z);
      while (e->left) { e->make(e->bestMove(0, nodes)); Record at = e->save(); e->load(at); }
      const int lead = e->turn == z.turn ? e->lead[0] : -e->lead[0]; wrong += lead != z.lead + z.rest;
      for (size_t i = begin[g]; i < begin[g + 1]; i++) out[i] = {in[i], {e->own[0][0], e->own[0][1]}};
      if (t == 0 && g % 4096 < size_t(threads)) { printf("%zu of %zu games, %.0f s\n", g, games, (Engine::clock() - t0) / 1000); fflush(stdout); }
    }
  });
  for (auto& t : pool) t.join();
  f = fopen(to, "wb"); if (!f || fwrite(out.data(), sizeof(Told), n, f) != n || fclose(f)) return 3;
  printf("%zu games, %zu positions, %.1f%% ended otherwise than recorded, %.0f s\n", games, n, 100.0 * wrong / games, (Engine::clock() - t0) / 1000); return 0;
}

static Knobs knobsOf(std::string& name, int* cores) {
  Knobs k; const size_t at = name.find(':'); if (at == std::string::npos) return k; std::string rest = name.substr(at + 1) + ","; name = name.substr(0, at);
  for (size_t p = 0, e; (e = rest.find(',', p)) != std::string::npos; p = e + 1) {
    const std::string one = rest.substr(p, e - p); const size_t q = one.find('='); const std::string w = one.substr(0, q); const double v = atof(one.c_str() + q + 1); bool known = false;
#define KNOB(n) if (w == #n) k.n = v, known = true;
    if (w == "cores") *cores = int(v), known = true;
    KNOB(lmcA) KNOB(lmcB) KNOB(lmcD) KNOB(div) KNOB(fut) KNOB(futD) KNOB(rev) KNOB(revD) KNOB(cutFrom) KNOB(proof) KNOB(corr)
    if (!known) { fprintf(stderr, "no such setting: %s\n", w.c_str()); exit(2); }
  }
  return k;
}
static int match(const std::string& a, const std::string& b, int pairs, double ms, int threads, u64 seed, double komi) {
  std::string fa = a, fb = b; int ca = 1, cb = 1; const Knobs ka = knobsOf(fa, &ca), kb = knobsOf(fb, &cb); auto na = netOf(fa), nb = netOf(fb); std::atomic<long> deepA{0}, deepB{0}, movesA{0}, movesB{0}; std::atomic<int> next{0}, wins{0}, first{0}, margin{0}, both{0}, none{0}; std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++) pool.emplace_back([&] {
    Crew cx(ca, 18, na.get()), cy(cb, 18, nb.get()); const int need[2] = {(int(std::floor(komi)) + 1) * POINT, -int(std::floor(komi)) * POINT}; cx.tune(ka, need); cy.tune(kb, need); Engine* const x = cx.chief.get();
    for (int i; (i = next++) < pairs;) {
      Rng g(seed * 7777777ull + u64(i)); u8 d[SLOTS]; deal(g, d); int won = 0;
      for (int seat = 0; seat < 2; seat++) {
        x->start(d); Record now = x->save();
        while (now.left) { Crew& w = now.turn == seat ? cx : cy; Engine& e = *w.chief; Report r; int m = w.bestMove(now, ms, 0, &r); if (now.left > 13) { (&e == x ? deepA : deepB) += r.depth; (&e == x ? movesA : movesB)++; } e.make(m); now = e.save(); }
        const int lead0 = now.turn == 0 ? now.lead : -now.lead; const bool w = (lead0 > komi ? 0 : 1) == seat; margin += seat == 0 ? lead0 : -lead0; won += w; if (seat == 0) first += w;
      }
      wins += won; both += won == 2; none += won == 0;
    }
  });
  for (auto& t : pool) t.join(); const double n = 2.0 * pairs, p = wins / n;
  // Most deals go to whoever moves first, so only deals one side wins from both seats tell the two apart.
  const double var = (0.25 * (both + none) - (p - 0.5) * (p - 0.5) * pairs) / pairs, err = 1.96 * std::sqrt(std::max(1e-9, var) / pairs);
  printf("%s against %s: %d of %.0f = %.1f%% +- %.1f; both seats %d, neither %d; moving first %d of %d; margin %.2f; depth %.1f and %.1f\n", a.c_str(), b.c_str(), wins.load(), n, 100 * p, 100 * err, both.load(), none.load(), first.load(), pairs, margin / n, double(deepA) / movesA, double(deepB) / movesB); return 0;
}

/** Thinks about one position for as long as it is told (0 seconds: until it is stopped or knows the answer) and says what it has so far. */
static int think(const std::string& netPath, double seconds, int cores, int tableBits, u64 seed, int played) {
  auto net = netOf(netPath); Crew crew(cores, tableBits, net.get()); Rng g(seed); u8 d[SLOTS]; deal(g, d); Engine e(12); e.setNet(net.get()); e.start(d);
  for (int i = 0; i < played; i++) { e.make(e.bestMove(0, 3000)); Record at = e.save(); e.load(at); }
  const double t0 = Engine::clock(); printf("%d tiles left, %d cores, %.0f MB for remembered positions\n", e.left, cores, double(sizeof(Engine::Slot) << tableBits) / 1048576);
  crew.chief->tell = [&](int depth, int move, int value, bool sure) { printf("%8.1f s  depth %2d  tile %d to cell %d turned %d  %+.2f points%s\n", (Engine::clock() - t0) / 1000, depth, move & 31, move >> 5 & 31, move >> 10, value / double(POINT), sure ? "  certain: everything tried" : ""); fflush(stdout); };
  Report r; crew.bestMove(e.save(), seconds * 1000, 0, &r); printf("%.1f s, %llu million positions\n", (Engine::clock() - t0) / 1000, (unsigned long long)(r.nodes / 1000000)); return 0;
}

int main(int c, char** v) {
  const std::string role = c > 1 ? v[1] : "";
  if (role == "check") return check(c > 2 ? atoi(v[2]) : 200);
  if (role == "play" && c >= 7) return play(v[2], atof(v[3]), strtoull(v[4], nullptr, 10), atoi(v[5]), strtoull(v[6], nullptr, 10), c > 7 ? v[7] : "hand");
  if (role == "finish" && c >= 7) return finish(v[2], v[3], v[4], atoi(v[5]), strtoull(v[6], nullptr, 10));
  if (role == "think" && c >= 7) return think(v[2], atof(v[3]), atoi(v[4]), atoi(v[5]), strtoull(v[6], nullptr, 10), c > 7 ? atoi(v[7]) : 0);
  if (role == "match" && c >= 8) return match(v[2], v[3], atoi(v[4]), atof(v[5]), atoi(v[6]), strtoull(v[7], nullptr, 10), c > 8 ? atof(v[8]) : 0);
  fprintf(stderr, "see the top of lamp.cpp\n"); return 2;
}
