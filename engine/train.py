"""Teaches the network from games made by `lamp play`: train.py OUT.net [--start OLD.pt] [--seconds S] GAMES.bin ...

Stops with an error when the numbers go wrong, so that a bad network never looks like a finished one."""
import argparse, ctypes, math, os, sys, time
import numpy as np
import torch

L1, L2, L3, BUCKETS, QUANT = int(os.environ.get('WIDE', 128)), 16, 32, 5, 512
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('games', nargs='+')
ap.add_argument('--start'); ap.add_argument('--seconds', type=float, default=60); ap.add_argument('--batch', type=int, default=16384); ap.add_argument('--rate', type=float, default=1e-3)
ap.add_argument('--flat', action='store_true', help='without the extra small layer')
ap.add_argument('--own', type=float, default=0, help='weight of also telling who ends up with every cell; the engine never needs that part')
ap.add_argument('--share', type=float, default=1, help='learn from this part of every file; the positions kept aside stay the same')
ap.add_argument('--plain', action='store_true', help='without the gains, which cost the engine time')
ap.add_argument('--card', action='store_true', help='keep every position in the memory of the graphics card')
ap.add_argument('--loaders', type=int, default=0, help='prepare batches ahead in so many threads')
ap.add_argument('--steps', type=int, default=0, help='stop after so many steps instead of --seconds, to compare two networks fairly')
ap.add_argument('--procs', type=int, default=1, help='share every batch among so many processes, for machines without a graphics card')
a = ap.parse_args()
rank = int(os.environ.get('RANK', 0))
if a.procs > 1 and 'RANK' not in os.environ:
    import subprocess
    env = dict(os.environ, MASTER_ADDR='127.0.0.1', MASTER_PORT=str(20000 + os.getpid() % 20000), WORLD_SIZE=str(a.procs), OMP_NUM_THREADS=str(max(1, int(os.environ.get('CORES', 96)) // a.procs)))
    crew = [subprocess.Popen([sys.executable, '-u', *sys.argv], env=dict(env, RANK=str(i))) for i in range(a.procs)]
    while any(p.poll() is None for p in crew):
        if any(p.poll() for p in crew):
            for p in crew: p.kill()
        time.sleep(0.2)
    sys.exit(max(abs(p.returncode) for p in crew))
torch.manual_seed(1)
if a.procs > 1: torch.distributed.init_process_group('gloo')
def say(*words):
    if rank == 0: print(*words, flush=True)
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feats.so'))
F = lib.feature_count()
row = np.dtype([('own', '<u4', 2), ('rich', '<u4'), ('pyramid', '<u4'), ('guard', 'u1', 25), ('kind', 'u1', 20), ('turn', 'u1'), ('left', 'u1'), ('lead', 'i1'), ('rest', 'i1'), ('seen', '<i2')])
told = np.dtype(row.descr + [('last', '<u4', 2)])
assert row.itemsize == 67 and told.itemsize == 75
data = np.concatenate([np.fromfile(g, dtype=told) for g in a.games])
assert (data['own'][:, 0] & (1 << 24 | 1)).any() and (data['left'] <= 20).all() and (data['turn'] <= 1).all(), 'not games of this kind'
rng = np.random.default_rng(1)
# Whole files are mixed; the last 2% of games in every file are kept aside. Positions of one game lie together.
hold = np.concatenate([np.arange(len(m)) >= len(m) * 0.98 for m in (np.memmap(g, dtype=told, mode='r') for g in a.games)])
place = np.concatenate([np.arange(n) / n for n in (len(np.memmap(g, dtype=told, mode='r')) for g in a.games)])
train, test = np.flatnonzero(~hold & (place < 0.98 * a.share)), np.random.default_rng(5).permutation(np.flatnonzero(hold)); del place
dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
threads = 2 if a.procs > 1 else int(os.environ.get('THREADS', 3))
say(f'{len(train)} positions to learn from, {len(test)} aside, on {dev}, {a.procs} processes')
rng = np.random.default_rng(1 + rank); train = train[rank::a.procs]; a.batch //= a.procs

class Net(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.first = torch.nn.EmbeddingBag(F + 1, L1, mode='sum', padding_idx=F)
        torch.nn.init.normal_(s.first.weight, 0, 0.05)
        s.first_bias = torch.nn.Parameter(torch.full((L1,), 0.3))
        s.mid = torch.nn.Parameter(torch.randn(1, L2, 2 * L1).repeat(BUCKETS, 1, 1) * 0.08)
        s.mid_bias = torch.nn.Parameter(torch.full((BUCKETS, L2), 0.4))
        s.last = torch.nn.Parameter(torch.randn(1, L2).repeat(BUCKETS, 1) * 0.8)
        s.last_bias = torch.nn.Parameter(torch.zeros(BUCKETS))
        s.owner = torch.nn.Parameter(torch.zeros(25, 2 * L1), requires_grad=a.own > 0); s.owner_bias = torch.nn.Parameter(torch.zeros(25), requires_grad=a.own > 0)
        grow = 0 if a.flat else 1
        s.deep = torch.nn.Parameter(torch.randn(1, L2, L3).repeat(BUCKETS, 1, 1) * 0.35 * grow, requires_grad=not a.flat)
        s.deep_bias = torch.nn.Parameter(torch.full((BUCKETS, L3), 0.3 * grow), requires_grad=not a.flat)
        s.deep_last = torch.nn.Parameter(torch.randn(1, L3).repeat(BUCKETS, 1) * 0.2 * grow, requires_grad=not a.flat)
    def forward(s, x, bucket):
        h = (s.first(x.view(2 * len(x), -1)) + s.first_bias).clamp(0, 1).view(len(x), 2 * L1)
        s.owners = h @ s.owner.T + s.owner_bias if a.own and s.training else None
        # Every stage's answer is worked out and the right one taken: far cheaper than copying the weights of the stage for each position.
        at = bucket[:, None, None]
        h = ((h @ s.mid.view(-1, 2 * L1).T).view(-1, BUCKETS, L2) + s.mid_bias).gather(1, at.expand(-1, 1, L2)).squeeze(1).clamp(0, 1)
        y = (h @ s.last.T + s.last_bias).gather(1, bucket[:, None]).squeeze(1)
        if a.flat: return y
        z = (torch.einsum('bi,kio->bko', h, s.deep) + s.deep_bias).gather(1, at.expand(-1, 1, L3)).squeeze(1).clamp(0, 1)
        return y + (z @ s.deep_last.T).gather(1, bucket[:, None]).squeeze(1)

net = Net().to(dev)
if a.start: net.load_state_dict(torch.load(a.start, map_location=dev))
opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.rate, weight_decay=1e-5)

def make(ids): # the slow part, away from the graphics card
    r = data[ids if a.loaders else np.sort(ids)]; plain = np.empty(len(r), dtype=row)
    for k in row.names: plain[k] = r[k]
    x = np.empty((len(r), 256), dtype=np.int16)
    lib.extract(plain.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(len(r)), x.ctypes.data_as(ctypes.c_void_p), threads)
    return r, torch.from_numpy(x).pin_memory() if dev == 'cuda' else torch.from_numpy(x)
def batch(ids):
    r, x = ids if isinstance(ids, tuple) else make(ids)
    x = x.to(dev).long()
    x[x < 0] = F
    t = lambda v, k=torch.float32: torch.from_numpy(np.ascontiguousarray(v)).to(dev, k)
    # The second player wins level games: half a point to whoever that is makes every result clear.
    lead = t(r['lead']) + torch.where(t(r['turn']) == 0, -0.5, 0.5)
    return x, t(np.minimum(BUCKETS - 1, r['left'] // 4), torch.long), lead, t(r['seen']) / 100, t(r['rest']), r

def loss_of(ids):
    x, bucket, lead, seen, rest, r = batch(ids)
    y = net(x, bucket)
    win = lambda v: torch.sigmoid((lead + v) / 2.5)
    goal = 0.5 * win(seen) + 0.5 * win(rest)
    loss = ((win(y) - goal) ** 2).mean() + 0.01 * torch.nn.functional.smooth_l1_loss(y, 0.5 * seen + 0.5 * rest)
    if a.own and net.training: # cells from the mover's side, as `see` turns them; cells left empty say nothing
        turn = r['turn'].astype(np.int64)[:, None]; cell = np.where(turn == 1, 24 - np.arange(25), np.arange(25)); who = np.arange(len(r))[:, None]
        bits = (r['last'][:, :, None] >> np.arange(25, dtype=np.uint32)) & 1; mine = bits[who, turn, cell]; theirs = bits[who, 1 - turn, cell]
        put = lambda v: torch.from_numpy(v.astype(np.float32)).to(dev)
        loss = loss + a.own * torch.nn.functional.binary_cross_entropy_with_logits(net.owners, put(mine), weight=put(mine | theirs))
    return loss

if a.card:
    # Features and targets of everything, once; a side never has more than 104 features, which is checked.
    N, SIDE = len(data), 104; X = torch.empty((N, 2 * SIDE), dtype=torch.int16, device=dev); C = {k: [] for k in ('turn', 'left', 'lead', 'rest', 'seen')}; O = torch.empty((N, 2), dtype=torch.int32, device=dev)
    cores = int(os.environ.get('CORES', 16)); t0 = time.time(); step_ = 1 << 19
    for b in range(0, N, step_):
        r = data[b:b + step_]; plain = np.empty(len(r), dtype=row)
        for k in row.names: plain[k] = r[k]
        x = np.empty((len(r), 256), dtype=np.int16); lib.extract(plain.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(len(r)), x.ctypes.data_as(ctypes.c_void_p), cores)
        assert x[:, SIDE:128].max() < 0 and x[:, 128 + SIDE:].max() < 0, 'more features than expected'
        X[b:b + len(r), :SIDE] = torch.from_numpy(x[:, :SIDE].copy()).to(dev); X[b:b + len(r), SIDE:] = torch.from_numpy(x[:, 128:128 + SIDE].copy()).to(dev)
        O[b:b + len(r)] = torch.from_numpy(r['last'].astype(np.int32)).to(dev)
        for k in C: C[k].append(torch.from_numpy(np.ascontiguousarray(r[k]).copy()).to(dev))
    C = {k: torch.cat(v) for k, v in C.items()}; del data
    train = torch.from_numpy(train).to(dev); test = torch.from_numpy(test).to(dev); shift = torch.arange(25, device=dev)
    say(f'{N} positions on the card in {time.time() - t0:.0f} s')
    def batch(ids):
        x = X[ids].long(); x[x < 0] = F
        if a.plain: x[x >= 1615] = F
        c = {k: v[ids].float() for k, v in C.items()}
        return x, (c['left'].long() // 4).clamp(max=BUCKETS - 1), c['lead'] + torch.where(c['turn'] == 0, -0.5, 0.5), c['seen'] / 100, c['rest'], ids
    def loss_of(ids):
        x, bucket, lead, seen, rest, _ = batch(ids); y = net(x, bucket); win = lambda v: torch.sigmoid((lead + v) / 2.5)
        loss = ((win(y) - (0.5 * win(seen) + 0.5 * win(rest))) ** 2).mean() + 0.01 * torch.nn.functional.smooth_l1_loss(y, 0.5 * seen + 0.5 * rest)
        if a.own and net.training:
            turn = C['turn'][ids].long(); last = O[ids].long(); cell = torch.where(turn[:, None] == 1, 24 - shift, shift)
            mine = last.gather(1, turn[:, None]) >> cell & 1; theirs = last.gather(1, 1 - turn[:, None]) >> cell & 1
            loss = loss + a.own * torch.nn.functional.binary_cross_entropy_with_logits(net.owners, mine.float(), weight=(mine | theirs).float())
        return loss
assert len(train) >= a.batch, 'too few positions for one batch'
def aside():
    net.eval()
    with torch.no_grad(): got = sum(loss_of(p).item() * len(p) for p in parts) / sum(map(len, parts))
    net.train()
    return got
def fail(why): print('FAILED:', why, flush=True); sys.exit(4)
parts = (torch.tensor_split if a.card else np.array_split)(test[:200000 if a.card else 60000], max(1, min(len(test), 200000 if a.card else 60000) // 4096))
# How wrong is somebody who always says "nothing changes from here"? A network has to be far better than that.
with torch.no_grad():
    keep = net.forward; net.forward = lambda x, b: torch.zeros(len(x), device=dev); naive = aside(); net.forward = keep
say(f'without a network: {naive:.5f}')
t0 = time.time(); step = 0; marks = 10; total = n = 0; best = (math.inf, None); mix = (lambda v: v[torch.randperm(len(v), device=dev)]) if a.card else rng.permutation
order = mix(train); at = 0; passes = 0
gone = 0
if a.loaders:
    import collections, concurrent.futures
    crew = concurrent.futures.ThreadPoolExecutor(a.loaders); waiting = collections.deque()
    def ahead():
        global at, order, passes
        while len(waiting) < 3 * a.loaders:
            if at + a.batch > len(order): order = mix(train); at = 0; passes += 1
            waiting.append(crew.submit(make, order[at:at + a.batch])); at += a.batch
        return waiting.popleft().result()
while gone < 1:
    for g in opt.param_groups: g['lr'] = a.rate * min(1, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * gone)))
    if not a.loaders and at + a.batch > len(order): order = mix(train); at = 0; passes += 1
    loss = loss_of(ahead() if a.loaders else order[at:at + a.batch]); at += 0 if a.loaders else a.batch
    opt.zero_grad(set_to_none=True); loss.backward()
    if a.procs > 1: # the mean of everybody's gradients, and the first process's clock, so that all stop together
        flat = torch.cat([p.grad.view(-1) for p in net.parameters() if p.requires_grad] + [torch.tensor([(time.time() - t0) / a.seconds * a.procs if rank == 0 else 0.0])])
        torch.distributed.all_reduce(flat); flat /= a.procs; k = 0
        for p in net.parameters():
            if p.requires_grad: p.grad.copy_(flat[k:k + p.numel()].view_as(p)); k += p.numel()
        gone = flat[-1].item()
    else: gone = (step + 1) / a.steps if a.steps else (time.time() - t0) / a.seconds
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    with torch.no_grad(): net.first.weight.clamp_(-1.9, 1.9)
    total += loss.detach(); n += 1
    if rank == 0 and marks and gone >= (11 - marks) / 10:
        marks -= 1; now = aside(); learned = float(total) / n; total = n = 0
        print(f'{time.time() - t0:.0f} s, step {step}, passes {passes + at / len(order):.1f}: learned {learned:.5f}, aside {now:.5f}', flush=True)
        if not math.isfinite(now) or not math.isfinite(learned): fail('the numbers blew up')
        if marks <= 7 and now > 0.8 * naive: fail('it is not learning')
        if now < best[0]: best = (now, {k: v.detach().clone() for k, v in net.state_dict().items()})
if rank: sys.exit(0)
if best[1] is None: fail('no result')
net.load_state_dict(best[1])
with torch.no_grad():
    x = batch(test[:4096])[0]; h = (net.first(x.view(2 * len(x), -1)) + net.first_bias).clamp(0, 1)
    dead = ((h <= 0).all(0) | (h >= 1).all(0)).sum().item()
print(f'best aside {best[0]:.5f}, {100 * best[0] / naive:.0f}% of no network; {dead} of {L1} units of the first layer are dead', flush=True)
if dead > L1 // 2: fail('most of the first layer is dead')
if best[0] > 0.7 * naive: fail('it learned too little')
if a.plain:
    with torch.no_grad(): net.first.weight[1615:] = 0
torch.save(net.state_dict(), a.out + '.pt')
with open(a.out, 'wb') as f:
    c = lambda p: p.detach().cpu().numpy()
    f.write(np.rint(c(net.first.weight)[:F] * QUANT).astype('<i2').tobytes())
    f.write(np.rint(c(net.first_bias) * QUANT).astype('<i2').tobytes())
    for p in (net.mid, net.mid_bias, net.last, net.last_bias, net.deep, net.deep_bias, net.deep_last): f.write(c(p).astype('<f4').tobytes())
print('written', a.out, os.path.getsize(a.out), 'bytes')
