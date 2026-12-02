// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Method (written fresh for this entry):
//   1. Exact line solving by dynamic programming: prefix/suffix feasibility
//      tables find every cell a row/column forces, propagated to a fixed point.
//   2. Belief propagation between rows and columns: each line's placements are
//      weighted by the perpendicular messages (a weighted placement DP), giving
//      per-cell log-odds that account for row/column interaction. Messages are
//      warm-started across search nodes and damped.
//   3. Depth-first search guided by those beliefs: branch on the unknown cell
//      with the most extreme belief, likelier value first. Fully deterministic:
//      fixed order, fixed node budgets, no clock and no randomness, so two runs
//      write identical bytes.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
//   MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories (local runs).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// Deterministic work budgets (node counts, never the clock). A node is one
// depth-first search call; the whole set stays inside the 60 s wall because
// each node's work is bounded and the budgets cap the total node count.
const MAX_NODES_PER_PUZZLE = 1500;
const MAX_NODES_TOTAL = 5000;
// Belief-propagation messages are clipped so placement weights cannot underflow
// on the longest lines (69 cells x e^-6 stays representable).
const CLIP = 6;
// BP rounds per search node (warm-started, so one round refreshes the beliefs).
const BP_ROUNDS = 1;

/** Parse puzzle.txt: "W H", then H row clues, then W column clues; "0" = empty clue. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/**
 * Exact line solver. `cells` holds UNKNOWN/EMPTY/FILLED for a line of length n
 * with block list `clue`. Writes deductions into `ded` (array of [index, value],
 * reused) and returns false when no placement is consistent with the known cells.
 * Prefix/suffix tables record which blocks fit where; a cell is forced filled
 * when no consistent placement leaves it empty, forced empty when none fills it.
 */
function solveLine(clue, cells, n, ded, scratch) {
  const m = clue.length;
  const W = m + 1;
  const fb = scratch.fb; // prefix count of cannot-fill cells
  const eb = scratch.eb; // prefix count of cannot-empty cells
  const pre = scratch.pre; // Uint8 (n+1) x (m+1)
  const suf = scratch.suf;
  fb[0] = 0;
  eb[0] = 0;
  for (let i = 0; i < n; i++) {
    fb[i + 1] = fb[i] + (cells[i] === EMPTY ? 1 : 0);
    eb[i + 1] = eb[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const placeable = (s, e) => fb[e] - fb[s] === 0;
  // pre[i][j]: blocks 0..j-1 fit in cells [0..i), other cells empty-compatible.
  pre.fill(0);
  pre[0] = 1;
  for (let i = 1; i <= n; i++) pre[i * W] = eb[i] === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      let v = 0;
      if (cells[i - 1] !== FILLED && pre[(i - 1) * W + j]) v = 1;
      const b = clue[j - 1];
      if (i >= b && placeable(i - b, i)) {
        if (j - 1 === 0) {
          if (pre[(i - b) * W]) v = 1;
        } else if (i - b - 1 >= 0 && cells[i - b - 1] !== FILLED && pre[(i - b - 1) * W + j - 1]) {
          v = 1;
        }
      }
      pre[i * W + j] = v;
    }
  }
  // suf[i][j]: blocks j..m-1 fit in cells [i..n), other cells empty-compatible.
  suf.fill(0);
  suf[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) suf[i * W + m] = cells[i] !== FILLED && suf[(i + 1) * W + m] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      let v = 0;
      if (cells[i] !== FILLED && suf[(i + 1) * W + j]) v = 1;
      const b = clue[j];
      if (i + b <= n && placeable(i, i + b)) {
        if (j === m - 1) {
          if (suf[(i + b) * W + m]) v = 1;
        } else if (i + b < n && cells[i + b] !== FILLED && suf[(i + b + 1) * W + j + 1]) {
          v = 1;
        }
      }
      suf[i * W + j] = v;
    }
  }
  if (!pre[n * W + m]) return false;
  const canEmpty = scratch.canEmpty;
  const canFill = scratch.canFill;
  for (let c = 0; c < n; c++) {
    canEmpty[c] = 0;
    canFill[c] = 0;
  }
  for (let c = 0; c < n; c++) {
    for (let j = 0; j <= m; j++) {
      if (pre[c * W + j] && suf[(c + 1) * W + j]) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < m; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (!placeable(s, s + b)) continue;
      // Prefix: blocks 0..j-1 before s, with a gap cell at s-1 when j > 0.
      let preOk;
      if (j === 0) preOk = pre[s * W] === 1;
      else if (s >= 1 && cells[s - 1] !== FILLED) preOk = pre[(s - 1) * W + j] === 1;
      else continue;
      if (!preOk) continue;
      // Suffix: blocks j+1.. after s+b, with a gap cell at s+b when j < m-1.
      const e = s + b;
      let sufOk;
      if (j === m - 1) sufOk = suf[e * W + m] === 1;
      else if (e < n && cells[e] !== FILLED) sufOk = suf[(e + 1) * W + j + 1] === 1;
      else continue;
      if (!sufOk) continue;
      for (let c = s; c < e; c++) canFill[c] = 1;
    }
  }
  ded.length = 0;
  for (let c = 0; c < n; c++) {
    if (cells[c] !== UNKNOWN) continue;
    if (!canEmpty[c]) ded.push([c, FILLED]);
    else if (!canFill[c]) ded.push([c, EMPTY]);
  }
  return true;
}

/**
 * Weighted line DP: the belief-propagation factor for one line. `aw[i]` / `bw[i]`
 * are the weights for cell i being filled / empty from the perpendicular factor
 * (1 / 0 for fixed cells). Writes into `out[c]` the line's message to cell c:
 * the log-odds that c is filled, excluding c's own incoming weight, so the two
 * factors' messages combine without double-counting. Returns false when the
 * line has no placement consistent with the fixed cells.
 */
function weightedLine(clue, cells, n, aw, bw, out, ws) {
  const m = clue.length;
  const W = m + 1;
  const F = ws.F;
  const B = ws.B;
  const prefP = ws.prefP;
  const prefZ = ws.prefZ;
  F.fill(0);
  B.fill(0); // reused scratch: unwritten corners (F[0][j>0], B[n][j<m]) must be 0
  // Prefix products (skipping zeros) + zero counts, for O(1) block products.
  // Prefix division alone breaks when a weight is 0 (0/0 = NaN), hence the counts.
  prefP[0] = 1;
  prefZ[0] = 0;
  for (let i = 0; i < n; i++) {
    prefZ[i + 1] = prefZ[i] + (aw[i] === 0 ? 1 : 0);
    prefP[i + 1] = prefP[i] * (aw[i] === 0 ? 1 : aw[i]);
  }
  const blockProd = (s, e, ex = -1) => {
    const z = prefZ[e] - prefZ[s] - (ex >= 0 && aw[ex] === 0 ? 1 : 0);
    if (z > 0) return 0;
    let p = prefP[e] / prefP[s];
    if (ex >= 0) p /= aw[ex];
    return p;
  };
  // Forward: F[i][j] = total weight of placements of blocks 0..j-1 in [0..i).
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * W] = F[(i - 1) * W] * bw[i - 1];
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      let v = F[(i - 1) * W + j] * bw[i - 1];
      const b = clue[j - 1];
      if (i >= b) {
        const bp = blockProd(i - b, i);
        if (bp > 0) {
          if (j - 1 === 0) v += F[(i - b) * W] * bp;
          else if (i - b - 1 >= 0) v += F[(i - b - 1) * W + j - 1] * bw[i - b - 1] * bp;
        }
      }
      F[i * W + j] = v;
    }
  }
  if (!(F[n * W + m] > 0)) return false;
  // Backward: B[i][j] = total weight of placements of blocks j..m-1 in [i..n).
  B[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) B[i * W + m] = B[(i + 1) * W + m] * bw[i];
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      let v = B[(i + 1) * W + j] * bw[i];
      const b = clue[j];
      if (i + b <= n) {
        const bp = blockProd(i, i + b);
        if (bp > 0) {
          if (j === m - 1) v += B[(i + b) * W + m] * bp;
          else if (i + b < n) v += bw[i + b] * B[(i + b + 1) * W + j + 1] * bp;
        }
      }
      B[i * W + j] = v;
    }
  }
  // Messages, one pass: E_c = weight of placements leaving c empty, A_c = weight
  // of placements filling c (c's own weight excluded in both).
  const Earr = new Float64Array(n);
  const Aarr = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    if (cells[c] !== UNKNOWN) continue;
    let E = 0;
    for (let j = 0; j <= m; j++) E += F[c * W + j] * B[(c + 1) * W + j];
    Earr[c] = E;
  }
  for (let j = 0; j < m; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      let wp;
      if (j === 0) wp = F[s * W];
      else if (s >= 1) wp = F[(s - 1) * W + j] * bw[s - 1];
      else continue;
      if (wp === 0) continue;
      const e = s + b;
      let ws;
      if (j === m - 1) ws = B[e * W + m];
      else if (e < n) ws = bw[e] * B[(e + 1) * W + j + 1];
      else continue;
      if (ws === 0) continue;
      const bp = blockProd(s, e);
      if (!(bp > 0)) continue;
      const base = wp * bp * ws;
      for (let c = s; c < e; c++) {
        if (cells[c] === UNKNOWN) Aarr[c] += base / aw[c];
      }
    }
  }
  for (let c = 0; c < n; c++) {
    if (cells[c] !== UNKNOWN) { out[c] = 0; continue; }
    const A = Aarr[c];
    const E = Earr[c];
    let l;
    if (E === 0 && A === 0) return false;
    if (E === 0) l = CLIP;
    else if (A === 0) l = -CLIP;
    else l = Math.log(A / E);
    out[c] = Math.max(-CLIP, Math.min(CLIP, l));
  }
  return true;
}

class PuzzleSolver {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.nodes = 0;
    this.nodeLimit = MAX_NODES_PER_PUZZLE;
    this.sharedUsed = 0;
    const maxN = Math.max(this.W, this.H);
    const maxM = Math.max(
      ...puzzle.rows.map((c) => c.length),
      ...puzzle.cols.map((c) => c.length),
    );
    // Scratch tables are oversized by one row/column on purpose: an index one
    // past the line end then reads a zero instead of undefined (see solveLine).
    const S = (maxN + 2) * (maxM + 2);
    this.scratch = {
      fb: new Int32Array(maxN + 1),
      eb: new Int32Array(maxN + 1),
      pre: new Uint8Array(S),
      suf: new Uint8Array(S),
      canEmpty: new Uint8Array(maxN),
      canFill: new Uint8Array(maxN),
      line: new Int8Array(maxN),
    };
    this.ded = [];
    // Belief-propagation messages (log-odds), warm-started across search nodes.
    this.rowMsg = new Float64Array(this.W * this.H);
    this.colMsg = new Float64Array(this.W * this.H);
    this.bpScratch = {
      F: new Float64Array((maxN + 1) * (maxM + 1)),
      B: new Float64Array((maxN + 1) * (maxM + 1)),
      prefP: new Float64Array(maxN + 1),
      prefZ: new Int32Array(maxN + 1),
    };
    this.bpAw = new Float64Array(maxN);
    this.bpBw = new Float64Array(maxN);
    this.bpCells = new Int8Array(maxN);
    this.bpOut = new Float64Array(maxN);
  }

  /** Propagate exact line deductions to a fixed point. False on contradiction. */
  propagate(grid) {
    const { W, H } = this;
    const dirtyR = new Uint8Array(H).fill(1);
    const dirtyC = new Uint8Array(W).fill(1);
    const queueR = [];
    const queueC = [];
    for (let y = 0; y < H; y++) queueR.push(y);
    for (let x = 0; x < W; x++) queueC.push(x);
    const line = this.scratch.line;
    while (queueR.length > 0 || queueC.length > 0) {
      while (queueR.length > 0) {
        const y = queueR.pop();
        if (!dirtyR[y]) continue;
        dirtyR[y] = 0;
        for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
        if (!solveLine(this.p.rows[y], line, W, this.ded, this.scratch)) return false;
        for (const [x, v] of this.ded) {
          const idx = y * W + x;
          if (grid[idx] === UNKNOWN) {
            grid[idx] = v;
            if (!dirtyC[x]) { dirtyC[x] = 1; queueC.push(x); }
          } else if (grid[idx] !== v) {
            return false;
          }
        }
      }
      while (queueC.length > 0) {
        const x = queueC.pop();
        if (!dirtyC[x]) continue;
        dirtyC[x] = 0;
        for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
        if (!solveLine(this.p.cols[x], line, H, this.ded, this.scratch)) return false;
        for (const [y, v] of this.ded) {
          const idx = y * W + x;
          if (grid[idx] === UNKNOWN) {
            grid[idx] = v;
            if (!dirtyR[y]) { dirtyR[y] = 1; queueR.push(y); }
          } else if (grid[idx] !== v) {
            return false;
          }
        }
      }
    }
    return true;
  }

  isSolved(grid) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  /** One belief-propagation sweep (damped, warm-started). False if a line is infeasible. */
  runBP(grid, rounds) {
    const { W, H, p } = this;
    const aw = this.bpAw;
    const bw = this.bpBw;
    const cells = this.bpCells;
    const out = this.bpOut;
    for (let r = 0; r < rounds; r++) {
      for (let y = 0; y < H; y++) {
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          cells[x] = grid[idx];
          if (cells[x] === UNKNOWN) unk++;
          if (cells[x] === FILLED) { aw[x] = 1; bw[x] = 0; }
          else if (cells[x] === EMPTY) { aw[x] = 0; bw[x] = 1; }
          else {
            const lo = Math.max(-CLIP, Math.min(CLIP, this.colMsg[idx]));
            const o = Math.exp(lo);
            const mx = Math.max(o, 1);
            aw[x] = o / mx;
            bw[x] = 1 / mx;
          }
        }
        if (unk > 0) {
          if (!weightedLine(p.rows[y], cells, W, aw, bw, out, this.bpScratch)) return false;
          for (let x = 0; x < W; x++) {
            const idx = y * W + x;
            if (grid[idx] === UNKNOWN) this.rowMsg[idx] = 0.5 * this.rowMsg[idx] + 0.5 * out[x];
          }
        }
      }
      for (let x = 0; x < W; x++) {
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const idx = y * W + x;
          cells[y] = grid[idx];
          if (cells[y] === UNKNOWN) unk++;
          if (cells[y] === FILLED) { aw[y] = 1; bw[y] = 0; }
          else if (cells[y] === EMPTY) { aw[y] = 0; bw[y] = 1; }
          else {
            const lo = Math.max(-CLIP, Math.min(CLIP, this.rowMsg[idx]));
            const o = Math.exp(lo);
            const mx = Math.max(o, 1);
            aw[y] = o / mx;
            bw[y] = 1 / mx;
          }
        }
        if (unk > 0) {
          if (!weightedLine(p.cols[x], cells, H, aw, bw, out, this.bpScratch)) return false;
          for (let y = 0; y < H; y++) {
            const idx = y * W + x;
            if (grid[idx] === UNKNOWN) this.colMsg[idx] = 0.5 * this.colMsg[idx] + 0.5 * out[y];
          }
        }
      }
    }
    return true;
  }

  belief(i) {
    return this.rowMsg[i] + this.colMsg[i];
  }

  /** Branch on the unknown cell with the most extreme belief, likelier value first. */
  pickBranch(grid) {
    let bestIdx = -1;
    let bestAbs = -1;
    let bestFirst = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = this.belief(i);
      const a = Math.abs(b);
      if (a > bestAbs) {
        bestAbs = a;
        bestIdx = i;
        bestFirst = b >= 0 ? FILLED : EMPTY;
      }
    }
    if (bestIdx < 0) return null;
    return [bestIdx, bestFirst];
  }

  /** Depth-first search. Returns a solved grid, null, or 'abort' (node budget). */
  dfs(grid, depth) {
    this.nodes++;
    if (this.nodes > this.nodeLimit || this.nodes > MAX_NODES_TOTAL - this.sharedUsed) {
      return 'abort';
    }
    if (!this.propagate(grid)) return null;
    if (this.isSolved(grid)) return grid;
    // Refresh beliefs briefly (warm-started); skipped on odd depths, where the
    // warm messages still guide well. A BP failure here is numerical (the exact
    // propagation above already proved every line feasible), so fall back to
    // unguided branching instead of pruning a feasible branch.
    if (depth % 2 === 0 && !this.runBP(grid, BP_ROUNDS)) {
      this.rowMsg.fill(0);
      this.colMsg.fill(0);
    }
    const branch = this.pickBranch(grid);
    if (!branch) return null;
    const [idx, first] = branch;
    const second = first === FILLED ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const next = grid.slice();
      next[idx] = v;
      const rMsg = this.rowMsg.slice();
      const cMsg = this.colMsg.slice();
      const r = this.dfs(next, depth + 1);
      if (r === 'abort') return 'abort';
      if (r) return r;
      this.rowMsg.set(rMsg);
      this.colMsg.set(cMsg);
    }
    return null;
  }

  /** Check a finished grid against every clue (safety net before reporting solved). */
  verify(grid) {
    const { W, H, p } = this;
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      const row = [];
      for (let x = 0; x < W; x++) row.push(grid[y * W + x] === FILLED);
      if (!same(clueOf(row), p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = [];
      for (let y = 0; y < H; y++) col.push(grid[y * W + x] === FILLED);
      if (!same(clueOf(col), p.cols[x])) return false;
    }
    return true;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H); // all UNKNOWN
    const result = this.dfs(grid, 0);
    if (result && result !== 'abort' && this.verify(result)) {
      return { grid: result, solved: true, nodes: this.nodes };
    }
    // Unsolved (or aborted): return the propagated partial grid, unknowns as empty.
    const partial = grid.slice();
    this.propagate(partial);
    return { grid: partial, solved: false, nodes: this.nodes };
  }
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let totalNodes = 0;
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new PuzzleSolver(puzzle);
  solver.sharedUsed = totalNodes;
  const { grid } = solver.solve();
  totalNodes += solver.nodes;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
