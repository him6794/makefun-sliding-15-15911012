#!/usr/bin/env python3
"""Sliding 15-puzzle: exact optimal solver.

IDA* with an additive disjoint pattern database (three groups of 5
tiles + blank). Tables are precomputed offline by 0-1 BFS (a blank slide
costs 1 when it moves a tile of the group, else 0) and shipped compressed
as pdb.lzma next to this file. A table is indexed by the factorial rank
of the partial permutation formed by the group's tiles (in group order)
followed by the blank. The heuristic is the sum of the three lookups.
"""
import lzma
import os
import sys

_GROUPS = ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15))
_TABLE_SIZE = 5765760  # 16P6
# tile -> (group index, digit position in the group's position tuple)
_TILE_POS = [None] * 16
for _gi, _grp in enumerate(_GROUPS):
    for _di, _t in enumerate(_grp):
        _TILE_POS[_t] = (_gi, _di)

_NBR = []
for _cell in range(16):
    _r, _c = divmod(_cell, 4)
    _ns = []
    if _r > 0:
        _ns.append(_cell - 4)
    if _r < 3:
        _ns.append(_cell + 4)
    if _c > 0:
        _ns.append(_cell - 1)
    if _c < 3:
        _ns.append(_cell + 1)
    _NBR.append(tuple(_ns))

# Falling-factorial multipliers for the rank computation: for item i
# (0..5) the multiplier is P(15-i, 5-i) = (15-i)! / (10-i)!.
_MULT = []
for _i in range(6):
    _f = 1
    for _j in range(5 - _i):
        _f *= 15 - _i - _j
    _MULT.append(_f)


def _load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdb.lzma")
    with open(path, "rb") as fh:
        blob = lzma.decompress(fh.read())
    return [blob[i * _TABLE_SIZE:(i + 1) * _TABLE_SIZE] for i in range(3)]


_TABLES = _load_tables()


def _rank(pos):
    """Factorial rank of a 6-item partial permutation (positions)."""
    used = 0
    rank = 0
    mult = _MULT
    for i, p in enumerate(pos):
        cnt = p - (used & ((1 << p) - 1)).bit_count()
        rank += cnt * mult[i]
        used |= 1 << p
    return rank


def _rank_delta(rank, pos, a, old_a, new_a, old_b, new_b):
    """Rank after swapping item a (old_a -> new_a) with blank (old_b -> new_b).
    Incremental: only items whose free-slots-below count changes contribute."""
    mult = _MULT
    if new_a > old_a:
        lo, hi, sgn = old_a, new_a, 1
    else:
        lo, hi, sgn = new_a, old_a, -1
    cntA = 0
    for j in range(a):
        if lo < pos[j] < hi:
            cntA += 1
    delta = mult[a] * ((new_a - old_a) - sgn * cntA)
    for i in range(a + 1, 5):
        if lo < pos[i] < hi:
            delta += sgn * mult[i]
    below_new = 0
    below_old = 0
    for j in range(5):
        if (new_a if j == a else pos[j]) < new_b:
            below_new += 1
        if pos[j] < old_b:
            below_old += 1
    delta += mult[5] * ((new_b - old_b) - (below_new - below_old))
    return rank + delta


def _solve(board):
    """A* (priority (f, -g)) with the additive 5-5-5 PDB heuristic.
    Group positions are carried as a flat bytes object (3 groups x 6
    positions) so child states are built by C-level bytearray copy;
    ranks are updated incrementally with the same delta formulas as
    the IDA* variant below."""
    import heapq
    pos_of = [0] * 16
    for cell, tile in enumerate(board):
        pos_of[tile] = cell
    gp_flat = bytearray()
    for grp in _GROUPS:
        for t in grp:
            gp_flat.append(pos_of[t])
        gp_flat.append(pos_of[0])
    ranks = tuple(_rank(list(gp_flat[i * 6:(i + 1) * 6])) for i in range(3))
    h = _TABLES[0][ranks[0]] + _TABLES[1][ranks[1]] + _TABLES[2][ranks[2]]
    if h == 0:
        return 0
    masks = []
    for grp in _GROUPS:
        mm = 0
        for t in grp:
            mm |= 1 << pos_of[t]
        masks.append(mm)
    start = bytes(board)
    heap = [(h, 0, 0, 0, start, bytes(gp_flat), ranks, tuple(masks))]
    best = {start: 0}
    cnt = 0
    _tables = _TABLES
    _nbr = _NBR
    _tile_pos = _TILE_POS
    _mult = _MULT
    while heap:
        _f, _ng, _c, g, bb, gp_b, rk, mk = heapq.heappop(heap)
        if best.get(bb, 1 << 30) < g:
            continue
        board_b = bytearray(bb)
        blank = board_b.index(0)
        if _tables[0][rk[0]] + _tables[1][rk[1]] + _tables[2][rk[2]] == 0:
            return g
        for nb in _nbr[blank]:
            tile = board_b[nb]
            gi, dpos = _tile_pos[tile]
            off = gi * 6
            if blank > nb:
                lo, hi, sgn = nb, blank, 1
            else:
                lo, hi, sgn = blank, nb, -1
            _cntA = 0; _wsum = 0; _bn = 0; _bo = 0
            for j in range(5):
                pj = blank if j == dpos else gp_b[off + j]
                if lo < pj < hi:
                    if j < dpos:
                        _cntA += 1
                    else:
                        _wsum += _mult[j]
                if pj < nb:
                    _bn += 1
                if gp_b[off + j] < blank:
                    _bo += 1
            delta = _mult[dpos] * ((blank - nb) - sgn * _cntA) + sgn * _wsum + _mult[5] * ((nb - blank) - (_bn - _bo))
            new_ranks = list(rk)
            new_ranks[gi] = rk[gi] + delta
            for gidx in range(3):
                if gidx == gi:
                    continue
                mm = mk[gidx]
                new_ranks[gidx] = rk[gidx] + ((nb - (mm & ((1 << nb) - 1)).bit_count()) - (blank - (mm & ((1 << blank) - 1)).bit_count())) * _mult[5]
            new_h = _tables[0][new_ranks[0]] + _tables[1][new_ranks[1]] + _tables[2][new_ranks[2]]
            new_board = bytearray(board_b)
            new_board[blank], new_board[nb] = tile, 0
            nb_bytes = bytes(new_board)
            ng = g + 1
            if best.get(nb_bytes, 1 << 30) <= ng:
                continue
            best[nb_bytes] = ng
            ngp = bytearray(gp_b)
            ngp[off + dpos] = blank
            ngp[5] = nb
            ngp[11] = nb
            ngp[17] = nb
            nmk = list(mk)
            nmk[gi] ^= (1 << nb) | (1 << blank)
            cnt += 1
            heapq.heappush(heap, (ng + new_h, -ng, cnt, ng, nb_bytes, bytes(ngp), tuple(new_ranks), tuple(nmk)))
    raise RuntimeError("unsolvable")


def _solve_ida(board):
    pos_of = [0] * 16
    for cell, tile in enumerate(board):
        pos_of[tile] = cell
    # Per-group position tuples: tiles in group order, then the blank.
    group_pos = []
    for grp in _GROUPS:
        group_pos.append([pos_of[t] for t in grp] + [pos_of[0]])
    ranks = [_rank(group_pos[g]) for g in range(3)]
    h = sum(_TABLES[g][ranks[g]] for g in range(3))
    if h == 0:
        return 0
    board = list(board)
    blank = board.index(0)
    sys.setrecursionlimit(10000)
    _tables = _TABLES
    _nbr = _NBR
    _tile_pos = _TILE_POS

    _mult5 = _MULT[5]

    def _blank_only_new_rank(mask, rank, old_b, new_b):
        old_cnt = old_b - (mask & ((1 << old_b) - 1)).bit_count()
        new_cnt = new_b - (mask & ((1 << new_b) - 1)).bit_count()
        return rank + (new_cnt - old_cnt) * _mult5

    _POW16 = [16 ** i for i in range(16)]
    _code0 = 0
    for _cell, _t in enumerate(board):
        _code0 += _t * _POW16[_cell]

    def dfs(g, bound, blank, prev_blank, group_pos, ranks, masks, h, seen, code):
        f = g + h
        if f > bound:
            return False, f
        prev = seen.get(code)
        if prev is not None and prev <= g:
            return False, bound + 1
        seen[code] = g
        if h == 0:
            return True, bound
        next_bound = 1 << 30
        cands = []
        for nb in _nbr[blank]:
            if nb == prev_blank:
                continue
            tile = board[nb]
            gi, dpos = _tile_pos[tile]
            new_ranks = list(ranks)
            _gp = group_pos[gi]; _rk = ranks[gi]
            if blank > nb:
                _lo, _hi, _sgn = nb, blank, 1
            else:
                _lo, _hi, _sgn = blank, nb, -1
            _cntA = 0
            for _j in range(dpos):
                if _lo < _gp[_j] < _hi:
                    _cntA += 1
            _delta = _MULT[dpos] * ((blank - nb) - _sgn * _cntA)
            for _i in range(dpos + 1, 5):
                if _lo < _gp[_i] < _hi:
                    _delta += _sgn * _MULT[_i]
            _bn = _bo = 0
            for _j in range(5):
                if (blank if _j == dpos else _gp[_j]) < nb:
                    _bn += 1
                if _gp[_j] < blank:
                    _bo += 1
            _delta += _MULT[5] * ((nb - blank) - (_bn - _bo))
            new_ranks[gi] = _rk + _delta
            for gidx in range(3):
                if gidx != gi:
                    _m = masks[gidx]; _rk = ranks[gidx]
                    _oc = blank - (_m & ((1 << blank) - 1)).bit_count()
                    _nc = nb - (_m & ((1 << nb) - 1)).bit_count()
                    new_ranks[gidx] = _rk + (_nc - _oc) * _mult5
            new_h = (_tables[0][new_ranks[0]]
                     + _tables[1][new_ranks[1]]
                     + _tables[2][new_ranks[2]])
            cands.append((new_h, nb, tile, new_ranks))
        for new_h, nb, tile, new_ranks in cands:
            board[blank], board[nb] = tile, 0
            _code = code + tile * (_POW16[blank] - _POW16[nb])
            gi, dpos = _tile_pos[tile]
            _old_mask = masks[gi]
            masks[gi] ^= (1 << nb) | (1 << blank)
            for gidx in range(3):
                group_pos[gidx][5] = nb
            group_pos[gi][dpos] = blank
            found, nb_bound = dfs(g + 1, bound, nb, blank, group_pos,
                                  new_ranks, masks, new_h, seen, _code)
            for gidx in range(3):
                group_pos[gidx][5] = blank
            group_pos[gi][dpos] = nb
            masks[gi] = _old_mask
            board[blank], board[nb] = 0, tile
            if found:
                return True, bound
            if nb_bound < next_bound:
                next_bound = nb_bound
        return False, next_bound

    _masks = []
    for _grp in _GROUPS:
        _m = 0
        for _t in _grp:
            _m |= 1 << pos_of[_t]
        _masks.append(_m)
    bound = h
    while True:
        found, bound = dfs(0, bound, blank, -1, group_pos, ranks, _masks, h, {}, _code0)
        if found:
            return bound



def _solve_dial(board):
    from collections import deque as _deque
    pos_of = [0] * 16
    for cell, tile in enumerate(board):
        pos_of[tile] = cell
    group_pos = []
    for grp in _GROUPS:
        group_pos.append([pos_of[t] for t in grp] + [pos_of[0]])
    ranks = [_rank(group_pos[g]) for g in range(3)]
    h0 = sum(_TABLES[g][ranks[g]] for g in range(3))
    if h0 == 0:
        return 0
    _mult = _MULT
    _mult5 = _MULT[5]
    _t0, _t1, _t2 = _TABLES
    start = bytes(board)
    buckets = {h0: _deque([(0, start, [list(q) for q in group_pos], ranks)])}
    best = {start: 0}
    cur_f = h0
    while buckets:
        if cur_f not in buckets or not buckets[cur_f]:
            cur_f = min(buckets)
            continue
        g, bbytes, gp, rk = buckets[cur_f].popleft()
        if not buckets[cur_f]:
            del buckets[cur_f]
        board = bytearray(bbytes)
        blank = board.index(0)
        if _t0[rk[0]] + _t1[rk[1]] + _t2[rk[2]] == 0:
            return g
        for nb in _NBR[blank]:
            tile = board[nb]
            gi, dpos = _TILE_POS[tile]
            pos = gp[gi]
            used = 0
            nr = 0
            for i in range(dpos):
                pi = pos[i]
                nr += (pi - (used & ((1 << pi) - 1)).bit_count()) * _mult[i]
                used |= 1 << pi
            nr += (blank - (used & ((1 << blank) - 1)).bit_count()) * _mult[dpos]
            used_a = used | (1 << blank)
            for i in range(dpos + 1, 5):
                pi = pos[i]
                nr += (pi - (used_a & ((1 << pi) - 1)).bit_count()) * _mult[i]
                used_a |= 1 << pi
            nr += (nb - (used_a & ((1 << nb) - 1)).bit_count()) * _mult[5]
            new_ranks = [rk[0], rk[1], rk[2]]
            new_ranks[gi] = nr
            for gidx in (0, 1, 2):
                if gidx != gi:
                    continue
                p2 = gp[gidx]
                mask = 0
                for i in range(5):
                    mask |= 1 << p2[i]
                old_cnt = blank - (mask & ((1 << blank) - 1)).bit_count()
                new_cnt = nb - (mask & ((1 << nb) - 1)).bit_count()
                new_ranks[gidx] = rk[gidx] + (new_cnt - old_cnt) * _mult5
            new_h = _t0[new_ranks[0]] + _t1[new_ranks[1]] + _t2[new_ranks[2]]
            new_board = bytearray(board)
            new_board[blank], new_board[nb] = tile, 0
            nb_bytes = bytes(new_board)
            ng = g + 1
            if best.get(nb_bytes, 1 << 30) <= ng:
                continue
            best[nb_bytes] = ng
            new_gp = [list(q) for q in gp]
            for gidx in range(3):
                new_gp[gidx][5] = nb
            new_gp[gi][dpos] = blank
            nf = ng + new_h
            buckets.setdefault(nf, _deque()).append((ng, nb_bytes, new_gp, new_ranks))
    raise RuntimeError("unsolvable")


def _solve_bytes(data):
    nums = data.split()
    boards = [[int(x) for x in nums[i:i + 16]]
              for i in range(0, len(nums) - 15, 16)]
    if len(boards) > 1:
        try:
            import multiprocessing as _mp
            try:
                nproc = len(os.sched_getaffinity(0))
            except (AttributeError, OSError):
                nproc = _mp.cpu_count()
            if nproc > 1:
                ctx = _mp.get_context("fork")
                with ctx.Pool(min(nproc, len(boards))) as pool:
                    return [str(r) for r in pool.map(_solve, boards)]
        except Exception:
            pass
    return [str(_solve(b)) for b in boards]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            for name in names:
                with open(os.path.join(in_dir, name), "rb") as fh:
                    data = fh.read()
                answers = _solve_bytes(data)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, name[:-3] + ".out"),
                          "w", encoding="utf-8") as fh:
                    fh.write("\n".join(answers) + "\n")
            return
    data = sys.stdin.buffer.read()
    sys.stdout.write("\n".join(_solve_bytes(data)) + "\n")


if __name__ == "__main__":
    main()
