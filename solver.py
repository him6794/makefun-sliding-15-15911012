#!/usr/bin/env python3
"""Optimal 15-puzzle solver via A* over an additive disjoint PDB.

Three disjoint tile groups (five tiles each, plus the blank) get
pattern-database tables built offline with 0-1 BFS, where sliding a
group tile costs one and any other slide costs zero. Each table is
indexed by the factorial rank of the group's tile positions (group
order) followed by the blank's position, and the heuristic is the sum
of the three table lookups. Tables ship as base64-encoded lzma in
pdb.b64 next to this module.
"""
import base64
import lzma
import os
import sys

GROUPS = ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15))
PDB_ENTRY_COUNT = 5765760  # permutations of 16 items taken 6 at a time

# For every tile: (which group it belongs to, its slot inside that
# group's position tuple).
TILE_GROUP = [None] * 16
for group_index, group in enumerate(GROUPS):
    for slot, tile in enumerate(group):
        TILE_GROUP[tile] = (group_index, slot)

# Legal blank destinations per board cell (row-major indices 0..15).
NEIGHBOURS = []
for cell in range(16):
    row, col = divmod(cell, 4)
    targets = []
    if row > 0:
        targets.append(cell - 4)
    if row < 3:
        targets.append(cell + 4)
    if col > 0:
        targets.append(cell - 1)
    if col < 3:
        targets.append(cell + 1)
    NEIGHBOURS.append(tuple(targets))

# Masks with the low ``x`` bits set, used to count set bits below a cell.
PREFIX_MASK = [mask for mask in ((1 << x) - 1 for x in range(17))]

# Falling-factorial weights for factorial ranking: position ``i`` of
# the 6-tuple is weighted by P(15 - i, 5 - i).
RANK_WEIGHT = []
for i in range(6):
    weight = 1
    for step in range(5 - i):
        weight *= 15 - i - step
    RANK_WEIGHT.append(weight)


def load_pdb_tables():
    """Decompress pdb.b64 and split it into the three group tables."""
    pdb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdb.b64")
    with open(pdb_path, "r", encoding="utf-8") as handle:
        raw = lzma.decompress(base64.b64decode(handle.read()))
    width = PDB_ENTRY_COUNT
    return [raw[start * width:(start + 1) * width] for start in range(3)]


PDB_TABLES = load_pdb_tables()

from itertools import combinations as _combinations

MASK_ID = [-1] * 65536
MASK_V = []
for _mask in _combinations(range(16), 5):
    _bits = 0
    for _cell in _mask:
        _bits |= 1 << _cell
    MASK_ID[_bits] = len(MASK_V)
    MASK_V.append(tuple(_cell - (_bits & ((1 << _cell) - 1)).bit_count() for _cell in range(16)))
del _combinations, _mask, _bits, _cell


def factorial_rank(positions):
    """Rank a 6-item partial permutation of board cells (0..15)."""
    seen = 0
    total = 0
    for index, cell in enumerate(positions):
        already_below = (seen & ((1 << cell) - 1)).bit_count()
        total += (cell - already_below) * RANK_WEIGHT[index]
        seen |= 1 << cell
    return total


def solve_one(board):
    """Return the fewest moves solving ``board`` (0 is the blank).

    A* ordered by (f, -g). The three groups' positions ride along as
    one flat bytearray (three groups, six positions each) so successor
    states are cheap copies; ranks are patched incrementally instead
    of being recomputed from scratch.
    """
    import heapq

    tile_at = {}
    for cell, tile in enumerate(board):
        tile_at[tile] = cell
    positions_flat = bytearray()
    for group in GROUPS:
        for tile in group:
            positions_flat.append(tile_at[tile])
        positions_flat.append(tile_at[0])
    current_ranks = tuple(
        factorial_rank(list(positions_flat[group * 6:(group + 1) * 6]))
        for group in range(3)
    )
    initial_h = (
        PDB_TABLES[0][current_ranks[0]]
        + PDB_TABLES[1][current_ranks[1]]
        + PDB_TABLES[2][current_ranks[2]]
    )
    if initial_h == 0:
        return 0

    group_masks = []
    for group in GROUPS:
        mask = 0
        for tile in group:
            mask |= 1 << tile_at[tile]
        group_masks.append(mask)

    opening = 0
    for cell, tile in enumerate(board):
        opening |= tile << (cell * 4)
    opening_blank = board.index(0)
    frontier = [(initial_h, 0, 0, 0, opening, positions_flat, current_ranks, group_masks, opening_blank, -1)]
    best_cost = {opening: 0}
    sequence = 0
    table0, table1, table2 = PDB_TABLES
    neighbours = NEIGHBOURS
    clear_nib = [~(15 << (c * 4)) for c in range(16)]
    shift = [c * 4 for c in range(16)]
    tile_group = TILE_GROUP
    weights = RANK_WEIGHT
    masks_below = PREFIX_MASK
    blank_weight = weights[5]
    push = heapq.heappush
    pop = heapq.heappop

    while frontier:
        _f, _neg_g, _seq, cost, state, group_positions, ranks, masks, blank, prev_blank = pop(frontier)
        if best_cost.get(state, 1 << 30) < cost:
            continue
        if _f == cost:  # f == g exactly when h == 0 (goal)
            return cost
        for dest in neighbours[blank]:
            if dest == prev_blank:
                continue
            moved_tile = (state >> (dest * 4)) & 15
            swapped_state = state & clear_nib[dest] | (moved_tile << shift[blank])
            next_cost = cost + 1
            if best_cost.get(swapped_state, 1 << 30) <= next_cost:
                continue
            group, slot = tile_group[moved_tile]
            offset = group * 6
            if blank > dest:
                low, high, direction = dest, blank, 1
            else:
                low, high, direction = blank, dest, -1
            crossing_before = 0
            weight_sum = 0
            below_dest = 0
            below_blank = 0
            group_positions_view = group_positions[offset:offset + 5]
            for j, position in enumerate(group_positions_view):
                moved_position = blank if j == slot else position
                if low < moved_position < high:
                    if j < slot:
                        crossing_before += 1
                    else:
                        weight_sum += weights[j]
                if moved_position < dest:
                    below_dest += 1
                if position < blank:
                    below_blank += 1
            updated_ranks = list(ranks)
            updated_ranks[group] = (
                ranks[group]
                + weights[slot] * ((blank - dest) - direction * crossing_before)
                + direction * weight_sum
                + blank_weight * ((dest - blank) - (below_dest - below_blank))
            )
            if group == 0:
                _v = MASK_V[MASK_ID[masks[1]]]; updated_ranks[1] = ranks[1] + (_v[dest] - _v[blank]) * blank_weight
                _v = MASK_V[MASK_ID[masks[2]]]; updated_ranks[2] = ranks[2] + (_v[dest] - _v[blank]) * blank_weight
            elif group == 1:
                _v = MASK_V[MASK_ID[masks[0]]]; updated_ranks[0] = ranks[0] + (_v[dest] - _v[blank]) * blank_weight
                _v = MASK_V[MASK_ID[masks[2]]]; updated_ranks[2] = ranks[2] + (_v[dest] - _v[blank]) * blank_weight
            else:
                _v = MASK_V[MASK_ID[masks[0]]]; updated_ranks[0] = ranks[0] + (_v[dest] - _v[blank]) * blank_weight
                _v = MASK_V[MASK_ID[masks[1]]]; updated_ranks[1] = ranks[1] + (_v[dest] - _v[blank]) * blank_weight
            next_h = table0[updated_ranks[0]] + table1[updated_ranks[1]] + table2[updated_ranks[2]]
            best_cost[swapped_state] = next_cost
            successor_positions = bytearray(group_positions)
            successor_positions[offset + slot] = blank
            successor_positions[offset + 5] = dest
            successor_masks = list(masks)
            successor_masks[group] ^= (1 << dest) | (1 << blank)
            sequence += 1
            push(frontier, (next_cost + next_h, -next_cost, sequence, next_cost, swapped_state, successor_positions, tuple(updated_ranks), successor_masks, dest, blank))
    raise RuntimeError("unsolvable board")


def solve_payload(data):
    """Solve every board in a whitespace-separated payload, in order."""
    numbers = data.split()
    boards = [
        [int(x) for x in numbers[start:start + 16]]
        for start in range(0, len(numbers) - 15, 16)
    ]
    if len(boards) > 1:
        try:
            import multiprocessing as mp

            try:
                worker_count = len(os.sched_getaffinity(0))
            except (AttributeError, OSError):
                worker_count = mp.cpu_count()
            if worker_count > 1:
                context = mp.get_context("fork")
                with context.Pool(min(worker_count, len(boards))) as pool:
                    return [str(result) for result in pool.map(solve_one, boards)]
        except Exception:
            pass
    return [str(solve_one(board)) for board in boards]


def entrypoint():
    """File-based mode when MAKEFUN_INPUT_DIR holds .in files, else stdin."""
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(input_dir):
        job_names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
        if job_names:
            for name in job_names:
                with open(os.path.join(input_dir, name), "rb") as handle:
                    payload = handle.read()
                answers = solve_payload(payload)
                os.makedirs(output_dir, exist_ok=True)
                with open(os.path.join(output_dir, name[:-3] + ".out"), "w", encoding="utf-8") as handle:
                    handle.write("\n".join(answers) + "\n")
            return
    sys.stdout.write("\n".join(solve_payload(sys.stdin.buffer.read())) + "\n")


if __name__ == "__main__":
    entrypoint()
