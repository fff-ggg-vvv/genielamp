# GenieLamp

Two engines with a neural network for the board game [Battle of Castles](https://github.com/DenysPiven/Battle-of-Castles-Board-Game) by Denys Piven.

**Play against them in the browser: https://fff-ggg-vvv.github.io/Battle-of-Castles-Board-Game/** (Bot, then GenieLamp Fast or GenieLamp Max in the list of levels).

| | GenieLamp Fast | GenieLamp Max |
|---|---|---|
| For | playing | analysis: think long, be more exact |
| Time a move | a fraction of a second is enough | as long as you let it, even a day |
| Network | first layer 128 a side, 0.6 MB | first layer 512 a side, 2.4 MB |
| Processor cores | one is enough | uses all you give it |

The older engine without a neural network, v2, is still here: one JavaScript file, `genielamp.js`, no dependencies.

## How strong they are

Elo from a short league, by the points (komi) the second player gets before comparing. The level Hard of the game is set to 1000 in every column.

| Player | Time a move | Komi 0 (the game's rule) | Komi 1.5 | Komi 2.5 |
|---|---|---|---|---|
| **GenieLamp Max** | 1 s, one core | **1762+** | **1672+** | **1679+** |
| **GenieLamp Fast** | 1 s | 1676 | 1613 | 1660 |
| **GenieLamp Fast** | 0.2 s | 1690 | 1652 | 1634 |
| GenieLamp Fast | 0.005 s | 1555 | 1488 | 1467 |
| GenieLamp v2, no network | 0.2 s | 1530 | 1433 | 1392 |
| Expert | up to 5 s | 1010 | 956 | 957 |
| Hard | | 1000 | 1000 | 1000 |
| Medium | | 926 | 907 | 895 |
| Easy | | 773 | 772 | 750 |

**The plus after Max:** it was measured with one second a move on one core. Its full power, many cores and long thinking, has not been tested, so its real strength may be higher.

**How sure this is:** roughly. The error is about 160 to 250 points for the GenieLamp engines against Hard, and 110 to 230 for the levels of the game. Max, and Fast with 0.2 s or 1 s, are too close for this league to say which is stronger: with one second each, Max won 206 games of 400 against Fast (komi 2.5). Clear are the gaps between the groups: the current Expert of the game (December 2026) won none of 36 games against Max and 2 of 60 against Fast with 0.2 s.

**Why three columns:** moving first is worth about 3 points. With the game's own rule the first seat alone is worth some 350 Elo here, so between strong players the seat decides most games and hides who is better. With 2.5 points for the second player it is worth only about 40. A komi of 2 would be the same as 2.5: leads are whole numbers and a tie goes to the second player.

`Easy` to `Expert` are the levels of the game itself. Every deal was played twice with the seats swapped; all 1,434 games are in `league3.jsonl`, and `node scripts/league3.mjs table` works out the table again.

## Run it on your computer

In the browser Max gets one processor core and 200 MB of memory. On your computer it gets everything you give it.

Recommended for Max: **8 processor cores or more and 16 GB of memory**; at least 4 cores and 8 GB. These are advice, not measurements. Fast runs on anything.

You need a C++20 compiler (macOS: `xcode-select --install`; Linux: `g++` or `clang++`; Windows: inside WSL) and, for the JavaScript side, Node 20 or newer.

```bash
git clone https://github.com/fff-ggg-vvv/genielamp.git
cd genielamp
make
```

This makes `bin/genielamp-fast` and `bin/genielamp-max`.

### Analyse a position

```bash
bin/genielamp-max nets/max.net cores 8 memory 8192
```

`memory` is in MB and holds what the engine has already worked out: for long thinking give it several thousand. Then type:

```
deal 3,17,0,5,9,12,1,19,8,4,2,14,6,18,10,7,16,11,13,15
go infinite
```

After every finished depth it prints the best move so far, and it goes on until you type `stop` or until everything has been tried:

```
info depth 9 move 15 17 0 points 2.55 certain 0 ms 1160
bestmove 15 17 0 points 2.55 depth 10 certain 0 wins unknown positions 890880
```

A move is the pyramid slot, the cell of the board (-1: the tile is thrown away) and the turn of the tile. `points` is the expected final lead of the side to move. `certain 1` means the rest of the game was played out completely: it is the exact result, not an estimate.

All commands:

| Command | What it does |
|---|---|
| `deal T0,T1,...,T19` | a new game; the 20 tile numbers in the pyramid, slot by slot |
| `position CELLS TILES WHO` | any position: 25 cells, each `.` or `owner:arrows:diamonds`; 20 tiles or `-`; who moves, 0 or 1 |
| `move SLOT CELL TURN` | plays a move |
| `go ms 60000` | thinks for a minute |
| `go infinite` | thinks until `stop` |
| `komi 2.5` | points given to the second player before comparing; 0 is the rule of the game |
| `stop`, `quit` | |

Slots, cells, tiles and arrows are numbered as in the game's own `src/engine.js`.

### From JavaScript

```js
import { openEngine } from './engine.mjs';

const engine = await openEngine('max', { cores: 8, memory: 8192 });
const move = await engine.bestMove(state, { ms: 60000, onInfo: console.log }); // state: as in the game's engine.js
// { slot, cell, rot, points, depth, certain }
engine.close();
```

Without `ms` it thinks until `engine.stop()`.

The networks learned the square board with the plain rules. The archived boards and rules of the game are not supported.

## How they work

- The search borrows its ideas from [Stockfish](https://github.com/official-stockfish/Stockfish) and is written from scratch for this game: iterative deepening, principal variation search, a table of known positions shared by all cores, late move reductions, futility pruning. Near the end it proves first who wins, then by how much.
- The network looks at the board from both sides: tiles, arrows, free cells, what is left in the pyramid and, for Max, what every open tile would win on every cell. The first layer is updated move by move, as in Stockfish's NNUE; behind it are layers of 16 and 32, with separate weights for five stages of the game.
- Both learned from 58 million positions the engine played against itself, half from the result of the game and half from what the search saw.

## Train your own

`engine/lamp.cpp` makes the games and plays matches between networks (`make bin/lamp`), `engine/train.py` learns from them (PyTorch), `engine/web.sh` makes the browser builds. The training games, over 4 GB, are not in the repository.

## Check

```bash
npm run game                    # clones the game into game/
node scripts/play3.mjs 6        # whole games by the game's own rules; every announced result must come true
node scripts/league3.mjs play expert:fast@200,fast@200:max@1000 10 4
npm run check                   # the older engine, v2
```
