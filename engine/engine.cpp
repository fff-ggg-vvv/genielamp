// GenieLamp as a program other programs talk to, line by line, like the engines of chess.
//   genielamp NET [cores N] [memory MB]
//   deal 3,17,0,...            a new game: the 20 tile numbers of the pyramid, slot by slot
//   move SLOT CELL TURN        play a move (CELL -1: the tile is thrown away)
//   position CELLS TILES WHO   any position: 25 cells "." or owner:arrows:diamonds, 20 tiles or "-", 0 or 1 to move
//   komi X                     points the second player gets before comparing (0; level games go to the second player)
//   go ms N | go infinite      think; every finished depth is reported, then "bestmove SLOT CELL TURN"
//   stop, quit
#include "words.hpp"
#include <iostream>

int main(int c, char** v) {
  if (c < 2) { fprintf(stderr, "genielamp NET [cores N] [memory MB]\n"); return 2; }
  int cores = 1, memory = 64; for (int i = 2; i + 1 < c; i += 2) { const std::string w = v[i]; if (w == "cores") cores = std::max(1, atoi(v[i + 1])); else if (w == "memory") memory = std::max(1, atoi(v[i + 1])); else { fprintf(stderr, "unknown: %s\n", v[i]); return 2; } }
  int bits = 12; while (bits < 32 && (sizeof(Engine::Slot) << (bits + 1)) <= size_t(memory) << 20) bits++;
  const auto net = Net::read(v[1]); Crew crew(cores, bits, net.get()); Engine board(4); Record at{}; double komi = 0; bool ready = false;
  std::atomic<bool> stop{false}; std::thread thinking; const auto say = [](const std::string& s) { std::cout << s << std::endl; };
  const auto still = [&] { stop = true; if (thinking.joinable()) thinking.join(); stop = false; };
  crew.chief->halt = &stop;
  say("genielamp ready, " + std::to_string(cores) + " cores, " + std::to_string((sizeof(Engine::Slot) << bits) >> 20) + " MB");
  for (std::string line; std::getline(std::cin, line);) {
    std::stringstream in(line); std::string word; in >> word;
    if (word.empty()) continue;
    if (word == "quit") break;
    if (word == "stop") { still(); continue; }
    still();
    if (word == "deal" || word == "position") {
      std::string cells, tiles, why; int turn = 0;
      if (word == "deal") { in >> tiles; for (int i = 0; i < CELLS; i++) cells += std::string(i ? "," : "") + (i == CASTLE[0] ? "0:0:0" : i == CASTLE[1] ? "1:0:0" : "."); } else in >> cells >> tiles >> turn;
      Record r; why = in.fail() ? "incomplete" : read(cells, tiles, turn, r); if (!why.empty()) { say("error " + why); continue; }
      at = r; board.load(at); ready = true; say("ok");
    } else if (word == "move") {
      int slot = -1, cell = -1, rot = -1; in >> slot >> cell >> rot; bool fine = false; if (in.fail() || !ready) { say("error move SLOT CELL TURN, after a position"); continue; }
      // Turns that look or act the same are listed once; any of them may be played.
      if (slot >= 0 && slot < SLOTS && board.open[board.ply] >> slot & 1 && rot >= 0 && rot < 4) {
        const int n = board.generate(), b = board.ply * ROOM; for (int i = b; i < b + n; i++) { const int to = board.moves[i] >> 5 & 31; fine |= cell < 0 ? to == DISCARD : to == cell; }
      }
      if (!fine) { say("error not a legal move"); continue; }
      board.make(slot | (cell < 0 ? DISCARD : cell) << 5 | (cell < 0 ? 0 : rot) << 10); at = board.save(); board.load(at); say("ok");
    } else if (word == "komi") { in >> komi; if (in.fail()) { komi = 0; say("error komi X"); } else say("ok"); }
    else if (word == "go") {
      std::string how; double ms = 1000; in >> how; if (how == "ms") in >> ms; else if (how == "infinite") ms = 0; if (in.fail() || (how != "ms" && how != "infinite") || !ready || !at.left) { say("error go ms N or go infinite, with tiles left"); continue; }
      const int whole = int(std::floor(komi)), need[2] = {(whole + 1) * POINT, -whole * POINT}; crew.tune(Knobs{}, need);
      thinking = std::thread([&, ms] {
        const double t0 = Engine::clock();
        crew.chief->tell = [&](int depth, int m, int value, bool sure) { std::stringstream s; s << "info depth " << depth << " move " << text(m) << " points " << value / double(POINT) << " certain " << sure << " ms " << int(Engine::clock() - t0); say(s.str()); };
        Report r; const int m = crew.bestMove(at, ms, 0, &r); std::stringstream s; s << "bestmove " << text(m) << " points " << r.value / double(POINT) << " depth " << r.depth << " certain " << r.exact << " wins " << (r.proven > 0 ? "yes" : r.proven < 0 ? "no" : "unknown") << " positions " << r.nodes; say(s.str());
      });
    } else say("error unknown: " + word);
  }
  still(); return 0;
}
