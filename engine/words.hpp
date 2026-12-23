// A position as text, shared by the program and the browser build: see engine.cpp for the words.
#pragma once
#include "lamp.hpp"
#include <sstream>
#include <string>
using namespace lamp;

inline std::vector<std::string> split(const std::string& s) { std::vector<std::string> out; std::stringstream in(s); for (std::string x; std::getline(in, x, ',');) out.push_back(x); return out; }

/** Reads a position; an empty answer means it is fine. */
inline std::string read(const std::string& cells, const std::string& tiles, int turn, Record& r) {
  const auto c = split(cells), t = split(tiles); r = Record{}; int points[2] = {0, 0}, arrows[CELLS] = {};
  if (c.size() != CELLS || t.size() != SLOTS || turn < 0 || turn > 1) return "need 25 cells, 20 tiles and 0 or 1";
  for (int i = 0; i < CELLS; i++) {
    if (c[i] == ".") continue; int owner = -1, mask = -1, diamonds = -1; char a = 0, b = 0; std::stringstream in(c[i]); in >> owner >> a >> mask >> b >> diamonds;
    if (in.fail() || a != ':' || b != ':' || owner < 0 || owner > 1 || mask < 0 || mask > 255 || diamonds < 0 || diamonds > 1) return "cell " + std::to_string(i) + " is not owner:arrows:diamonds";
    r.own[owner] |= 1u << i; if (diamonds) r.rich |= 1u << i; points[owner] += 1 + diamonds; arrows[i] = mask;
  }
  const u32 taken = r.own[0] | r.own[1]; bool used[SLOTS] = {};
  if (!(taken >> CASTLE[0] & 1) || !(taken >> CASTLE[1] & 1)) return "the castles stand on cells 22 and 2";
  for (int i = 0; i < CELLS; i++) for (int m = arrows[i]; m; m &= m - 1) { const int d = low(u32(m)), n = T.next[i][d]; if (n >= 0 && !(taken >> n & 1)) r.guard[n] |= u8(1 << (d ^ 4)); }
  for (int i = 0; i < SLOTS; i++) {
    if (t[i] == "-") continue; char* end; const long k = strtol(t[i].c_str(), &end, 10);
    if (*end || t[i].empty() || k < 0 || k >= SLOTS || used[k]) return "tile " + t[i] + " is unknown or there twice"; used[k] = true;
    r.pyramid |= 1u << i; r.kind[i] = u8(T.kindOf[k]); r.left++;
  }
  r.turn = u8(turn); r.lead = (signed char)(points[turn] - points[1 - turn]); return "";
}

inline std::string text(int m) { const int cell = m >> 5 & 31; return std::to_string(m & 31) + " " + std::to_string(cell == DISCARD ? -1 : cell) + " " + std::to_string(m >> 10); }
