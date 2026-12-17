#!/usr/bin/env python3
"""timeline.py RUN.log [DUMP]: what each frame waited for.

Reads the "[tl]" lines of a run with ?env=VOLAND_TIMELINE=1 (core/common/timeline.h;
the "threads" drive command logs them) and walks back from each presented
frame through whatever held it up: the thread that ran, the one that woke
it, the GPU thread's record that moved the fence, the thread that queued it.
Prints the time per frame on that path by thread and by reason.
"""
import bisect, collections, re, sys

KINDS = {0: "none", 1: "sleep", 2: "sync", 3: "lock", 4: "cond", 5: "address", 6: "off-core"}
DEVICE = 0xFFFFFFFF
GPU = "GPU"

def dumps(path):
    cur, out, last = [], [], None
    for line in open(path, errors="replace"):
        i = line.find("[tl] ")
        if i < 0:
            continue
        if line[i:] == last:  # perf.mjs prints a warning twice
            continue
        last = line[i:]
        for t, k, a, b in re.findall(r"([0-9a-f]+)([RIBWGLSQFP])([0-9a-f]+),([0-9a-f]+)", line[i + 5:]):
            e = (int(t, 16), k, int(a, 16), int(b, 16))
            if cur and cur[-1][1] == "P" and k != "P":
                out.append(cur); cur = []
            cur.append(e)
    if cur:
        out.append(cur)
    return out

class Trace:
    def __init__(self, ev):
        self.prio = {a: (b >> 8, b & 255) for t, k, a, b in ev if k == "P"}
        ev = sorted((e for e in ev if e[1] != "P"), key=lambda e: e[0])
        self.ev = ev
        # per thread: segments (start, end, state, detail); state run / ready / wait
        self.seg = collections.defaultdict(list)
        state, core_last = {}, {}
        def put(t, th, s, d=None):
            if th in state:
                t0, s0, d0 = state[th]
                self.seg[th].append((t0, max(t, t0), s0, d0))
            state[th] = (t, s, d)
        self.gpu, self.land, self.sync, self.queue, self.frames, fr = [], [], [], {}, [], {}
        g0 = l0 = None
        for t, k, a, b in ev:
            if k == "R":
                old = core_last.get(a)
                if old is not None and old != b and state.get(old, (0, ""))[1] == "run":
                    put(t, old, "ready", "preempted")
                core_last[a] = b
                for c, x in core_last.items():
                    if c != a and x == b:
                        core_last[c] = None
                put(t, b, "run")
            elif k == "I":
                old = core_last.get(a)
                if old is not None and state.get(old, (0, ""))[1] == "run":
                    put(t, old, "ready", "yielded")
                core_last[a] = None
            elif k == "B":
                put(t, a, "wait", (b >> 32, b & DEVICE))
            elif k == "W":
                if a in core_last.values():  # still its core's last: runs on without an R
                    put(t, a, "run", ("woken", b))
                else:
                    put(t, a, "ready", ("woken", b))
            elif k == "G":
                if a: g0 = (t, b)
                elif g0: self.gpu.append((g0[0], t, g0[1])); g0 = None
            elif k == "L":
                if a: l0 = t
                elif l0: self.land.append((l0, t, b)); l0 = None
            elif k == "S": self.sync.append((t, a, b))
            elif k == "Q": self.queue[b - 1] = (t, a)
            elif k == "F":
                if a: fr[b] = t
                elif b in fr: self.frames.append((fr.pop(b), t, b))
        for th in list(state):
            put(ev[-1][0], th, "end")
        self.starts = {th: [s[0] for s in v] for th, v in self.seg.items()}
        self.gstart = [g[0] for g in self.gpu]
        self.stime = [s[0] for s in self.sync]

    def at(self, th, t):
        i = bisect.bisect_left(self.starts.get(th, []), t) - 1
        return self.seg[th][i] if i >= 0 else None

    def land_in(self, a, b):
        return sum(max(0, min(y, b) - max(x, a)) for x, y, _ in self.land if y > a and x < b)

def walk(tr, t, th, stop):
    """[(who, reason, us)] from time t on thread th back to `stop`."""
    out = []
    def add(who, why, a, b):
        a = max(a, stop)
        if b > a: out.append((who, why, b - a, a))
    for _ in range(20000):  # equal stamps could loop
        if t <= stop: break
        if th == GPU:
            i = bisect.bisect_left(tr.gstart, t) - 1
            if i < 0: break
            a, b, n = tr.gpu[i]
            if b < t: add(GPU, "idle", b, t); t = b
            land = tr.land_in(max(a, stop), t)
            if land: out.append((GPU, "waits for texels", land, a))
            if t - max(a, stop) > land: out.append((GPU, "works", t - max(a, stop) - land, a))
            prev = tr.gpu[i - 1][1] if i else a
            t = a
            if n in tr.queue and tr.queue[n][0] > prev - 100 and a - prev > 20:
                th = tr.queue[n][1]  # it was waiting for this submission
            continue
        s = tr.at(th, t)
        if not s: break
        a, _, st, d = s
        if st == "run":
            f = next(((x, y) for x, y, w in tr.frames if w == th and x < t and y > a and y <= t), None)
            if f and f[1] - f[0] > 100:  # the present's wait for the GPU thread's last frame
                add(th, "run", f[1], t); t = f[1]; th = GPU
                continue
            add(th, "run", a, t); t = a
            if d and d[0] == "woken": st, d = "ready", d  # falls to the waker below
            else: continue
        elif st == "ready":
            add(th, "ready, no core", a, t); t = a
        if st == "ready":
            if not (d and d[0] == "woken"): continue
            w = tr.at(th, t)
            kind, what = w[3] if w and w[2] == "wait" else (0, 0)
            if d[1] != DEVICE and d[1] != th:
                th = d[1]
                continue
            i = bisect.bisect_right(tr.stime, t) - 1
            if kind in (2, 5) and i >= 0 and w and tr.stime[i] >= w[0]:  # the fence that moved
                add(th, "fence reached, not yet seen", tr.stime[i], t)
                t = tr.stime[i]; th = GPU
                continue
            if w: add(th, "waits: %s %x" % (KINDS.get(kind, kind), what), w[0], t); t = w[0]
            continue
        if st == "wait":
            add(th, "waits: %s %x" % (KINDS.get(d[0], d[0]), d[1]), a, t); t = a
        elif st == "end":
            t = a
        if t == a and a <= tr.ev[0][0]: break
    return out

def main():
    ds = dumps(sys.argv[1])
    want = [int(sys.argv[2])] if len(sys.argv) > 2 else range(len(ds))
    total, n, wall = collections.Counter(), 0, 0
    for i in want:
        tr = Trace(ds[i])
        fr = tr.frames
        if len(fr) < 4: print("dump", i, "frames", len(fr)); continue
        one = collections.Counter()
        for p, q in zip(fr[1:], fr[2:]):
            for who, why, us, _ in walk(tr, q[1], q[2], p[1]):
                one[(who, why)] += us
        m = len(fr) - 2; w = fr[-1][1] - fr[1][1]
        waits = [y - x for x, y, _ in fr[2:]]
        print("dump %d: %d events, %d frames, %.1f ms/frame, present waits %.1f ms (max %.1f), explained %.0f%%" % (
            i, len(tr.ev), m, w / m / 1000, sum(waits) / m / 1000, max(waits) / 1000, 100 * sum(one.values()) / w))
        total += one; n += m; wall += w
    if not n: return
    print("\ncritical path, ms per frame (%d frames of %.1f ms)" % (n, wall / n / 1000))
    for (who, why), us in total.most_common(24):
        name = who if who == GPU else "thread %d (prio %s core %s)" % ((who,) + tr.prio.get(who, ("?", "?")))
        print("  %6.2f  %4.1f%%  %-30s %s" % (us / n / 1000, 100 * us / wall, name, why))

main()
