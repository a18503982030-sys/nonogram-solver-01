// Nonogram solver: line-automaton DP propagation + full probing + DFS.
// Deterministic: the search budget is counted in work units, never in time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0, FIL = 1, EMP = 2;

// ---------- one line: automaton DP over block placements ----------
// States: gap j (j blocks done, last cell empty or start) has id j, j = 0..k.
// Inside block j with t cells placed (1..b[j]) has id (k+1) + off[j] + (t-1).
// Reachability/counts live in generation-stamped workspace arrays, so a call
// costs O(n * states) with no clearing. Result views are valid until the
// next lineDP call on the same workspace.
type WS = {
  Fg: Int32Array; Bg: Int32Array; CF: Float64Array; CB: Float64Array;
  tF: Int32Array; tE: Int32Array;
  forced: Int8Array; cntF: Float64Array; cntE: Float64Array;
  stride: number; gen: number;
};
function makeWS(maxN: number, maxS: number): WS {
  const stride = maxS, size = (maxN + 1) * stride;
  return {
    Fg: new Int32Array(size), Bg: new Int32Array(size),
    CF: new Float64Array(size), CB: new Float64Array(size),
    tF: new Int32Array(maxS), tE: new Int32Array(maxS),
    forced: new Int8Array(maxN), cntF: new Float64Array(maxN), cntE: new Float64Array(maxN),
    stride, gen: 0,
  };
}

// Returns false on contradiction; else fills ws.forced / ws.cntF / ws.cntE and
// the line's completion count and DP cost into `out`.
function lineDP(ws: WS, n: number, blocks: number[], line: Int8Array, out: { ways: number; cost: number }): boolean {
  const k = blocks.length;
  let sum = 0;
  for (let j = 0; j < k; j++) sum += blocks[j];
  const S = k + 1 + sum;
  const { Fg, Bg, CF, CB, tF, tE, forced, cntF, cntE } = ws;
  const st = ws.stride;
  const gen = ++ws.gen;
  tF.fill(-1, 0, S); tE.fill(-1, 0, S);
  let off = 0;
  for (let j = 0; j <= k; j++) {
    tE[j] = j;
    if (j < k) { tF[j] = k + 1 + off; off += blocks[j]; }
  }
  off = 0;
  for (let j = 0; j < k; j++) {
    const base = k + 1 + off;
    for (let t = 1; t <= blocks[j]; t++) {
      const s = base + (t - 1);
      if (t < blocks[j]) tF[s] = s + 1;
      else tE[s] = j + 1;
    }
    off += blocks[j];
  }
  // forward
  Fg[0] = gen; CF[0] = 1;
  for (let i = 0; i < n; i++) {
    const c = line[i], iS = i * st, nS = (i + 1) * st;
    for (let s = 0; s < S; s++) {
      if (Fg[iS + s] !== gen) continue;
      const w = CF[iS + s];
      if (c !== EMP && tF[s] >= 0) {
        const t = tF[s];
        if (Fg[nS + t] !== gen) { Fg[nS + t] = gen; CF[nS + t] = w; }
        else CF[nS + t] += w;
      }
      if (c !== FIL && tE[s] >= 0) {
        const t = tE[s];
        if (Fg[nS + t] !== gen) { Fg[nS + t] = gen; CF[nS + t] = w; }
        else CF[nS + t] += w;
      }
    }
  }
  // backward
  const nS = n * st;
  if (k === 0) { Bg[nS] = gen; CB[nS] = 1; }
  else {
    Bg[nS + k] = gen; CB[nS + k] = 1;
    const last = S - 1; // inside(k-1, b[k-1]) is the highest state id
    Bg[nS + last] = gen; CB[nS + last] = 1;
  }
  for (let i = n - 1; i >= 0; i--) {
    const c = line[i], iS = i * st, nS2 = (i + 1) * st;
    for (let s = 0; s < S; s++) {
      let w = 0, ok = false;
      if (c !== EMP && tF[s] >= 0 && Bg[nS2 + tF[s]] === gen) { ok = true; w += CB[nS2 + tF[s]]; }
      if (c !== FIL && tE[s] >= 0 && Bg[nS2 + tE[s]] === gen) { ok = true; w += CB[nS2 + tE[s]]; }
      if (ok) { Bg[iS + s] = gen; CB[iS + s] = w; }
    }
  }
  if (Bg[0] !== gen) return false;
  out.ways = CB[0];
  out.cost = n * S;
  for (let i = 0; i < n; i++) {
    let canF = false, canE = false, f = 0, e = 0;
    const iS = i * st, nS2 = (i + 1) * st;
    for (let s = 0; s < S; s++) {
      if (Fg[iS + s] !== gen) continue;
      const w = CF[iS + s];
      if (tF[s] >= 0 && Bg[nS2 + tF[s]] === gen) { canF = true; f += w * CB[nS2 + tF[s]]; }
      if (tE[s] >= 0 && Bg[nS2 + tE[s]] === gen) { canE = true; e += w * CB[nS2 + tE[s]]; }
    }
    if (!canF && !canE) return false;
    cntF[i] = f; cntE[i] = e;
    forced[i] = canF && !canE ? FIL : canE && !canF ? EMP : UNK;
  }
  return true;
}

// ---------- whole-puzzle propagation ----------
type Puzzle = {
  w: number; h: number;
  rows: number[][]; cols: number[][];
  cells: Int8Array;
  cFR: Float64Array; cER: Float64Array; // completion counts from the row DP
  cFC: Float64Array; cEC: Float64Array; // completion counts from the column DP
  ways: Float64Array; // per line: completion count from its last counted DP
  budget: { left: number };
  ws: WS;
  lineBuf: Int8Array;
};

function lineLen(p: Puzzle, li: number) { return li < p.h ? p.w : p.h; }
function lineBlocks(p: Puzzle, li: number) { return li < p.h ? p.rows[li] : p.cols[li - p.h]; }
function cellIndex(p: Puzzle, li: number, i: number) { return li < p.h ? li * p.w + i : i * p.w + (li - p.h); }
function crossLine(p: Puzzle, li: number, i: number) { return li < p.h ? p.h + i : i; }

function getLine(p: Puzzle, li: number, out: Int8Array) {
  if (li < p.h) { const y = li; for (let x = 0; x < p.w; x++) out[x] = p.cells[y * p.w + x]; }
  else { const x = li - p.h; for (let y = 0; y < p.h; y++) out[y] = p.cells[y * p.w + x]; }
}

// Propagate to a fixed point. With counts=false the DP runs reachability-only
// in effect (counts are computed but not stored) -- used for cheap probes.
// Returns false on contradiction or budget out.
function propagate(p: Puzzle, seedLines: number[] | null, counts: boolean): boolean {
  const nl = p.h + p.w;
  const dirty = new Uint8Array(nl);
  const queue: number[] = [];
  if (seedLines) { for (const li of seedLines) if (!dirty[li]) { dirty[li] = 1; queue.push(li); } }
  else for (let i = 0; i < nl; i++) { dirty[i] = 1; queue.push(i); }
  const out = { ways: 0, cost: 0 };
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++];
    dirty[li] = 0;
    const n = lineLen(p, li);
    const line = p.lineBuf.subarray(0, n);
    getLine(p, li, line);
    if (!lineDP(p.ws, n, lineBlocks(p, li), line, out)) return false;
    if (counts) p.ways[li] = out.ways;
    p.budget.left -= out.cost;
    if (p.budget.left <= 0) return false;
    for (let i = 0; i < n; i++) {
      const idx = cellIndex(p, li, i);
      if (counts) {
        if (li < p.h) { p.cFR[idx] = p.ws.cntF[i]; p.cER[idx] = p.ws.cntE[i]; }
        else { p.cFC[idx] = p.ws.cntF[i]; p.cEC[idx] = p.ws.cntE[i]; }
      }
      const f = p.ws.forced[i];
      if (f !== UNK && p.cells[idx] === UNK) {
        p.cells[idx] = f;
        const cl = crossLine(p, li, i);
        if (!dirty[cl]) { dirty[cl] = 1; queue.push(cl); }
      }
    }
  }
  return true;
}

function isComplete(p: Puzzle) {
  for (let i = 0; i < p.cells.length; i++) if (p.cells[i] === UNK) return false;
  return true;
}

function clonePuzzle(p: Puzzle, forProbe: boolean): Puzzle {
  return {
    w: p.w, h: p.h, rows: p.rows, cols: p.cols,
    cells: new Int8Array(p.cells),
    // probe clones share the heuristic arrays: their propagations run with
    // counts=false and never write them, and probing reads only the parent's
    cFR: forProbe ? p.cFR : new Float64Array(p.cFR),
    cER: forProbe ? p.cER : new Float64Array(p.cER),
    cFC: forProbe ? p.cFC : new Float64Array(p.cFC),
    cEC: forProbe ? p.cEC : new Float64Array(p.cEC),
    ways: forProbe ? p.ways : new Float64Array(p.ways),
    budget: p.budget, // shared on purpose: one meter for the whole search
    ws: p.ws, lineBuf: p.lineBuf, // shared scratch; used strictly depth-first
  };
}

// combined completion-count estimates for a cell (row count x column count)
function combF(p: Puzzle, i: number) { return p.cFR[i] * p.cFC[i]; }
function combE(p: Puzzle, i: number) { return p.cER[i] * p.cEC[i]; }

// Full probing: for every unknown cell, try each value on a throwaway clone;
// a value whose propagation contradicts fixes the opposite value in place.
// Repeat until a whole pass fixes nothing. False on contradiction/budget out.
function probeAll(p: Puzzle): boolean {
  for (;;) {
    if (isComplete(p)) return true;
    if (p.budget.left <= 0) return false;
    const cand: number[] = [];
    for (let i = 0; i < p.cells.length; i++) if (p.cells[i] === UNK) cand.push(i);
    cand.sort((a, b) => Math.max(combF(p, a), combE(p, a)) - Math.max(combF(p, b), combE(p, b)));
    let changed = false;
    for (const idx of cand) {
      if (p.cells[idx] !== UNK) continue;
      if (p.budget.left <= 0) return false;
      const x = idx % p.w, y = (idx / p.w) | 0;
      for (const v of [FIL, EMP]) {
        const q = clonePuzzle(p, true);
        q.cells[idx] = v;
        if (!propagate(q, [y, p.h + x], false)) {
          if (p.budget.left <= 0) return false;
          p.cells[idx] = v === FIL ? EMP : FIL;
          changed = true;
          if (!propagate(p, [y, p.h + x], false)) return false;
          break;
        }
      }
    }
    if (!changed) return true;
    if (!propagate(p, null, true)) return false; // refresh counts after a fruitful pass
  }
}

function dfs(p: Puzzle): boolean {
  if (!probeAll(p)) return false;
  if (isComplete(p)) return true;
  if (p.budget.left <= 0) return false;
  // branch on the unknown cell whose larger combined count is smallest
  let best = -1, bestMax = Infinity;
  for (let i = 0; i < p.cells.length; i++) {
    if (p.cells[i] !== UNK) continue;
    const m = Math.max(combF(p, i), combE(p, i));
    if (m < bestMax) { bestMax = m; best = i; }
  }
  if (best < 0) return true;
  const order = combF(p, best) >= combE(p, best) ? [FIL, EMP] : [EMP, FIL];
  const x = best % p.w, y = (best / p.w) | 0;
  for (const v of order) {
    if (p.budget.left <= 0) return false;
    const q = clonePuzzle(p, false);
    q.cells[best] = v;
    if (propagate(q, [y, p.h + x], true) && dfs(q)) {
      p.cells.set(q.cells);
      return true;
    }
  }
  return false;
}

function solvePuzzle(w: number, h: number, rows: number[][], cols: number[][], budget: { left: number }, cap: number): Int8Array {
  let maxS = 0;
  for (const b of [...rows, ...cols]) {
    let s = b.length + 1;
    for (const x of b) s += x;
    if (s > maxS) maxS = s;
  }
  const local = { left: Math.min(cap, budget.left) };
  const startLeft = local.left;
  const p: Puzzle = {
    w, h, rows, cols,
    cells: new Int8Array(w * h),
    cFR: new Float64Array(w * h), cER: new Float64Array(w * h),
    cFC: new Float64Array(w * h), cEC: new Float64Array(w * h),
    ways: new Float64Array(h + w).fill(Infinity),
    budget: local,
    ws: makeWS(Math.max(w, h), maxS),
    lineBuf: new Int8Array(Math.max(w, h)),
  };
  let solved = false;
  if (propagate(p, null, true)) solved = dfs(p);
  budget.left -= startLeft - local.left;
  if (!solved) {
    // Deterministic best effort: keep every fixed cell; fill the rest by the
    // combined DP majority where known, else empty. Format stays valid.
    for (let i = 0; i < p.cells.length; i++) {
      if (p.cells[i] === UNK) p.cells[i] = combF(p, i) > combE(p, i) ? FIL : EMP;
    }
  }
  return p.cells;
}

// ---------- driver ----------
function parsePuzzle(text: string) {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (s: string) => {
    const t = s.trim();
    if (t === '' || t === '0') return [] as number[];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [], cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x] ?? '0'));
  return { w, h, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const parsed = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
// One shared work pool for the set, spent smallest-first: every puzzle is
// worth the same, so the winnable ones are secured before the big ones draw
// their long-shot shares of what remains. All arithmetic is on work units:
// the split is identical on every run.
const TOTAL_BUDGET = 1_400_000_000;
const pool = { left: TOTAL_BUDGET };
const order = [...parsed].sort((a, b) => a.w * a.h - b.w * b.h);
let bigLeft = 0;
for (const q of parsed) if (q.w * q.h > 2600) bigLeft++;
const results = new Map<string, Int8Array>();
for (const q of order) {
  const area = q.w * q.h;
  let cap: number;
  if (area <= 800) cap = 40_000_000;
  else if (area <= 2600) cap = 180_000_000;
  else { cap = Math.min(Math.floor(pool.left / bigLeft), 220_000_000); bigLeft--; }
  results.set(q.id, solvePuzzle(q.w, q.h, q.rows, q.cols, pool, cap));
}
for (const q of parsed) {
  const cells = results.get(q.id)!;
  const out: string[] = [];
  for (let y = 0; y < q.h; y++) {
    let s = '';
    for (let x = 0; x < q.w; x++) s += cells[y * q.w + x] === FIL ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(O, q.id), { recursive: true });
  writeFileSync(join(O, q.id, 'solution.txt'), out.join('\n') + '\n');
}
