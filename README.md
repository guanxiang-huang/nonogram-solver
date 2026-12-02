# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/guanxiang-huang/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/guanxiang-huang/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver written for make.fun's
“Build the best nonogram solver, 2 December 2026” bounty.

## Method

1. **Exact line solving** — each row and column is solved by dynamic
   programming (prefix/suffix feasibility tables), propagated to a fixed
   point. This finds every cell a single line forces.
2. **Belief propagation** — each line's placements are weighted by the
   messages coming from the perpendicular lines (a weighted placement DP),
   producing per-cell log-odds that account for row/column interaction.
   Messages are warm-started across search nodes and damped.
3. **Guided backtracking search** — when propagation stalls, the search
   branches on the unknown cell with the most extreme belief, trying the
   likelier value first.

The search is fully deterministic: fixed branch order, fixed node budgets,
no clock and no randomness, so two runs write identical bytes.

## Usage

```
node main.ts
```

Reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories, e.g.
for a local run on the practice set:

```
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Practice set

On the kit's practice set (10 puzzles, 15–70 a side) this solves 9 of 10
within the 60-second wall budget on one CPU; the remaining puzzle is
answered with its propagated partial grid.

## License

MIT — see `LICENSE`.
