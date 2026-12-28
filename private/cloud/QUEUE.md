# Cloud mechanism queue

Each item is one cloud session's job: research the idea, implement it in our own code as
`private/src/mech/<key>.py`, test it, then run it over its target sizes. See `MECH_TASK.md` for the
procedure. A run claims an item by creating the branch `claude/mech-<key>` (first push wins).
Items are in priority order: the expected yield on our remaining gap, highest first.

Where the gap is (2026-12-27, own total about 23.19, best published sum 22.05): sizes 401-1000 hold
about 0.69 of the remaining 1.15; sizes whose best published side has fractional part 0.8-0.97 hold
0.69; 85 sizes still use a whole-number (plain grid) side. Records at large n tilt 25-41% of their
squares, in one or two angle families (17-19, 21-23, about 41 degrees), with tilted squares in bands
along the box edges and the diagonal. Credit and background for every public idea: `private/research/public_methods.md`.

---

## tilted_lattice (large n, 400-1000)
Idea: fill most of the box with a periodic lattice of squares all tilted by one angle theta (rows of
squares in contact, each row shifted by a fixed offset), and keep upright squares only in the border
strips where the lattice cannot reach. Records at large n use a single angle family of 17-23 degrees,
which is what such lattices produce. Credit: Kearney and Shiu (2002) for tilted strips; the angle
family observation is ours, from statistics of the published records.
Build: for a side L and angle theta, generate the lattice inside the box with an exact count (largest
set of lattice squares fully inside, then greedy upright fill of the leftover border), bisect L for each
n, scan theta and the lattice offset, then polish with `pack.compact.compact_rot` and finalize.
Success: beats our side on some n in 400-1000 (start with the 20 largest gaps there).

## band_anneal (n 300-900)
Idea: a thick tilted band along the anti-diagonal with upright triangles in the two corners, then a
soft annealing relaxation that lets the band settle. Credit: Kaggle forum thread 755628 ("thick
diagonal band"). Our first try (`pack/bandseed.py`, exact MIS count) ended 0.01-0.10 above the public
results at 585-797 because it had no relaxation: the band never settled.
Build: our bandseed seeds (read it), a penalty-energy relaxation that shrinks the box while overlap
is penalised (see `pack/soft.py`, `pack/resoft.py`), then `compact_rot`. Sweep band width and offset per n.
Success: beats our side on some n in 300-900.

## island_ga (n 20-200)
Idea: an island genetic algorithm over soft (penalty) packings: several populations evolve
separately, with crossover by cutting two parent packings along a line and joining the halves, and
occasional migration between islands. Credit: GeiserX "methods_soft" (public island GA notes).
Build: in our own code on top of `pack/soft.py`; seeds from our own packings of n, n+1 minus one and
n+2 minus two; finish each elite with `compact_rot`.
Success: beats our side on some of the biggest small-n gaps (107, 65, 82, 85, 88, 50, 70, 108, 71).

## transplant (n 100-1000)
Idea: replace a region of our packing for n with the matching region of our packing for another
size m at the same or smaller side (for example the tilted core of m dropped into the upright frame of
n), then repair overlaps and compact. Credit: Ross Wade ("transplant", design notes, CC BY 4.0).
Public authors report that cut-and-paste usually ends one square short, so pair it with a deletion or
an extra upright refill, and use our contact loads (`pack/tighten.contact_loads`) to pick the cut.
Success: beats our side on some n.

## quench (n 50-400)
Idea: perturb and squeeze: shake a subset of squares, then shrink the box under a soft overlap
penalty until it jams, then restore feasibility with the LP compactor. Credit: Evan Daniel (fq
engine, MIT) and alessandrodaldossi. Our `pack/resoft.py` was weak on public packings but was never
tested on ours, which are looser and should respond better.
Build: a fast numba quench loop, many short trials per size, keep the best.
Success: beats our side on some n.

## symmetric_search (n 20-150)
Idea: impose a symmetry (180-degree rotation, or a mirror on the diagonal) so that only half the
squares are free; the search space halves and the quench or hop converges much faster. Many
best-known small packings are symmetric. Credit: classical; Friedman's catalogue shows many
symmetric records (we do not copy layouts).
Build: symmetric seeds from our own packings, a symmetric soft relaxation, `compact_rot` without the
symmetry constraint at the end.
Success: beats our side on some n in 20-150.
