// What the network sees, for train.py: the engine's own `see`, so that training and playing cannot differ.
#include "lamp.hpp"
#include <thread>
using namespace lamp;
extern "C" int feature_count() { return FEATURES; }
/** For `n` records: the features of the side to move and of the other side, one after another, 128 places each, -1 where empty. */
extern "C" void extract(const Record* r, long n, i16* out, int threads) {
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++) pool.emplace_back([=] {
    for (long i = n * t / threads; i < n * (t + 1) / threads; i++) { u32 own[2] = {r[i].own[0], r[i].own[1]}; Gains g; gainsOf(own, r[i].rich, r[i].guard, openOf(r[i].pyramid), r[i].kind, g); for (int s = 0; s < 2; s++) {
      Bits b; see(r[i].own, r[i].rich, r[i].guard, r[i].pyramid, openOf(r[i].pyramid), r[i].kind, g, s ? 1 - r[i].turn : r[i].turn, b);
      i16* o = out + (i * 2 + s) * 128; int k = 0;
      for (int w = 0; w < WORDS; w++) for (u64 m = b.w[w]; m && k < 128; m &= m - 1) o[k++] = i16(w * 64 + __builtin_ctzll(m));
      while (k < 128) o[k++] = -1;
    } }
  });
  for (auto& t : pool) t.join();
}
