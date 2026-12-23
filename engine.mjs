// GenieLamp Fast and Max for Node: starts the program and talks to it.
//   const engine = await openEngine('max', { cores: 8, memory: 1024 });
//   const answer = await engine.bestMove(state, { ms: 60000, onInfo: console.log });
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const here = (path) => fileURLToPath(new URL(path, import.meta.url));

/** A position of the game (src/engine.js) in the words of the program. */
export const describe = (state) => `position ${state.board.map((t) => (t ? `${t.owner}:${t.mask}:${t.crowns}` : '.')).join(',')} ${state.pyramid.map((t) => t ?? '-').join(',')} ${state.turn}`;

export async function openEngine(name = 'fast', { cores = 1, memory = 64, komi = 0, program = here(`bin/genielamp-${name}`), net = here(`nets/${name}.net`) } = {}) {
  const child = spawn(program, [net, 'cores', cores, 'memory', memory].map(String), { stdio: ['pipe', 'pipe', 'inherit'] });
  let hear = null, broken = null;
  const fail = (error) => { broken = error; hear?.('error ' + error.message); };
  child.on('error', fail);
  child.on('close', (code) => fail(new Error(`the engine ended (${code})`)));
  createInterface({ input: child.stdout }).on('line', (line) => hear?.(line));
  const until = (word, onInfo) => new Promise((resolve, reject) => {
    if (broken) { reject(broken); return; }
    hear = (line) => {
      if (line.startsWith('info')) { onInfo?.(parse(line)); return; }
      if (line.startsWith('error')) { hear = null; reject(new Error(line.slice(6))); } else if (line.startsWith(word)) { hear = null; resolve(line); }
    };
  });
  const tell = (line, word, onInfo) => { const answer = until(word, onInfo); child.stdin.write(line + '\n'); return answer; };
  await until('genielamp ready');
  if (komi) await tell(`komi ${komi}`, 'ok');
  return {
    /** Thinks for `ms`, or without `ms` until stop() or until everything has been tried. */
    async bestMove(state, { ms = 0, onInfo } = {}) {
      await tell(describe(state), 'ok');
      return parse(await tell(ms > 0 ? `go ms ${ms}` : 'go infinite', 'bestmove', onInfo));
    },
    stop() { child.stdin.write('stop\n'); },
    close() { child.removeAllListeners('close'); child.stdin.end('quit\n'); },
  };
}

function parse(line) {
  const w = line.split(' ');
  const at = w[0] === 'bestmove' ? 1 : w.indexOf('move') + 1;
  const value = (key) => w[w.indexOf(key) + 1];
  return { slot: +w[at], cell: +w[at + 1], rot: +w[at + 2], points: +value('points'), depth: +value('depth'), certain: value('certain') === '1' };
}
