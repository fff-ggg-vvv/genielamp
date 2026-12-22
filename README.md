# GenieLamp

A search engine for the board game [Battle of Castles](https://github.com/DenysPiven/Battle-of-Castles-Board-Game) by Denys Piven. Plain JavaScript, one file, no dependencies, no neural network. It runs in the browser and in Node.

It borrows its ideas from [Stockfish](https://github.com/official-stockfish/Stockfish); the code is written from scratch for this game.

## How strong it is

All bots in one league, square board, 60 ms a move for the experts and GenieLamp, every deal played twice with the seats swapped:

```
player             Elo   +-  games   (hard = 1000; moving first is worth 11)
v2                1772  183    160
v1                1648  172    240
hard              1000    0    560
expert             965   65    320
medium             653   61    680
easy               323   83    600
random            -253  144    400
```

`random` to `expert` are the bots of the game itself; `expert` normally thinks for 5 seconds. With those 5 seconds against 0.1 s for GenieLamp v2, GenieLamp won 13 games of 16. The gap between the game's bots and GenieLamp is only roughly known, because they win so few games.

Moving first matters a lot between strong players: in 1,440 games between v2 and close variants of it the first player won 94%.

## How it works

- The board lives in 32-bit integers; a move is made and taken back in place.
- Iterative deepening, principal variation search, aspiration windows, a transposition table, killer moves, history, late move reductions, futility pruning.
- Positions are named by what their empty cells see, and values are kept relative to the score, so different games meet in the same table entry.
- The end of the game is solved exactly: first who wins, then by how much. With a second a move that begins with about 10 to 12 of the 20 tiles left.
- The evaluation is a sum of 12 readable features with weights that change as the pyramid empties. In v2 the weights are fitted by least squares to 880 games of the engine against itself.

## Use

```js
import { createEngine } from './genielamp.js';
import { SQUARE, newGame, applyMove } from './game/src/engine.js';

const engine = createEngine(SQUARE);
let state = newGame();
const report = {};
const move = engine.bestMove(state, { ms: 1000, report }); // { slot, cell, rot }
state = applyMove(state, move);
```

`report` tells the depth, the expected lead in points and what was proven. `engine.whoWins(state, ms)` answers 0, 1 or null when there was not enough time. All four boards of the game work; the weights are fitted on the square one. The archived rules (chain reaction, relay) are not supported.

## Check and measure

The scripts need the game next to the engine; it is not part of this repository:

```bash
npm run game                                       # clones the game into game/
npm run check                                      # the engine against the game's own rules and brute force
node scripts/match.mjs expert 20 100 4             # 20 deals, 100 ms a move, 4 processes
node scripts/league.mjs play v1:v2,expert:v2 40    # more league games
npm run league                                     # the Elo table
node scripts/tune.mjs 400 8000 > weights.json      # fit the weights again
```
