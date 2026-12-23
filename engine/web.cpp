// GenieLamp for the browser (WebAssembly), one core. The page's worker puts the network into memory and asks; every
// finished depth is told at once, so a page may end the worker at any moment and keep the last answer.
#include "words.hpp"
#include <emscripten.h>
EM_JS(void, tell, (const char* line), { Module.tell(UTF8ToString(line)); });
static Net net; static std::unique_ptr<Engine> engine; static std::string answer;
extern "C" {
EMSCRIPTEN_KEEPALIVE void* netRoom() { return &net; }
EMSCRIPTEN_KEEPALIVE int netSize() { return int(sizeof net); }
EMSCRIPTEN_KEEPALIVE void start(int tableBits) { engine = std::make_unique<Engine>(tableBits); engine->setNet(&net); }
EMSCRIPTEN_KEEPALIVE const char* think(const char* cells, const char* tiles, int turn, double ms) {
  Record at; answer = read(cells, tiles, turn, at); if (!answer.empty() || !at.left) { answer = "error " + (answer.empty() ? "no tiles left" : answer); return answer.c_str(); }
  engine->load(at); const double t0 = Engine::clock();
  const auto line = [&](const char* word, int depth, int m, int value, bool sure) { std::stringstream s; s << word << " depth " << depth << " move " << text(m) << " points " << value / double(POINT) << " certain " << sure << " ms " << int(Engine::clock() - t0) << " positions " << engine->nodes; return s.str(); };
  engine->tell = [&](int depth, int m, int value, bool sure) { tell(line("info", depth, m, value, sure).c_str()); };
  Report r; const int m = engine->bestMove(ms, 0, &r); answer = line("best", r.depth, m, r.value, r.exact); return answer.c_str();
}
}
