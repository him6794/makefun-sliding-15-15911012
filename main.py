#!/usr/bin/env python3
"""Sliding 15-puzzle: exact optimal solver.

A* with an additive disjoint pattern database (three groups of 5
tiles + blank). Tables are precomputed offline by 0-1 BFS (a blank slide
costs 1 when it moves a tile of the group, else 0) and shipped compressed as pdb.b64 (base64 of lzma) next to this file. A table is indexed by the factorial rank
of the partial permutation formed by the group's tiles (in group order)
followed by the blank. The heuristic is the sum of the three lookups.
"""
import base64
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
_BELOW = [(1 << _x) - 1 for _x in range(17)]
_MULT = []
for _i in range(6):
    _f = 1
    for _j in range(5 - _i):
        _f *= 15 - _i - _j
    _MULT.append(_f)


def _load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdb.b64")
    with open(path, "r", encoding="utf-8") as fh:
        blob = lzma.decompress(base64.b64decode(fh.read()))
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


def _solve(board):
    """A* (priority (f, -g)) with the additive 5-5-5 PDB heuristic.
    Group positions are carried as a flat bytearray (3 groups x 6
    positions) so child states are built by C-level bytearray copy;
    ranks are updated incrementally with the same delta formulas."""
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
    mk = []
    for grp in _GROUPS:
        mm = 0
        for t in grp:
            mm |= 1 << pos_of[t]
        mk.append(mm)
    start = bytes(board)
    blank0 = start.index(0)
    heap = [(h, 0, 0, 0, start, gp_flat, ranks, mk, blank0)]
    best = {start: 0}
    cnt = 0
    _t0, _t1, _t2 = _TABLES
    _nbr = _NBR
    _tile_pos = _TILE_POS
    _mult = _MULT
    _below = _BELOW
    _push = heapq.heappush
    _pop = heapq.heappop
    _m5 = _mult[5]
    while heap:
        _f, _ng, _c, g, bb, gp_b, rk, mk, blank = _pop(heap)
        if best.get(bb, 1 << 30) < g:
            continue
        if _t0[rk[0]] + _t1[rk[1]] + _t2[rk[2]] == 0:
            return g
        for nb in _nbr[blank]:
            tile = bb[nb]
            nb_b = bytearray(bb)
            nb_b[blank], nb_b[nb] = tile, 0
            nb_bytes = bytes(nb_b)
            ng = g + 1
            if best.get(nb_bytes, 1 << 30) <= ng:
                continue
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
            new_rk = list(rk)
            new_rk[gi] = rk[gi] + _mult[dpos] * ((blank - nb) - sgn * _cntA) + sgn * _wsum + _m5 * ((nb - blank) - (_bn - _bo))
            if gi == 0:
                mm = mk[1]; new_rk[1] = rk[1] + ((nb - (mm & _below[nb]).bit_count()) - (blank - (mm & _below[blank]).bit_count())) * _m5
                mm = mk[2]; new_rk[2] = rk[2] + ((nb - (mm & _below[nb]).bit_count()) - (blank - (mm & _below[blank]).bit_count())) * _m5
            elif gi == 1:
                mm = mk[0]; new_rk[0] = rk[0] + ((nb - (mm & _below[nb]).bit_count()) - (blank - (mm & _below[blank]).bit_count())) * _m5
                mm = mk[2]; new_rk[2] = rk[2] + ((nb - (mm & _below[nb]).bit_count()) - (blank - (mm & _below[blank]).bit_count())) * _m5
            else:
                mm = mk[0]; new_rk[0] = rk[0] + ((nb - (mm & _below[nb]).bit_count()) - (blank - (mm & _below[blank]).bit_count())) * _m5
                mm = mk[1]; new_rk[1] = rk[1] + ((nb - (mm & _below[nb]).bit_count()) - (blank - (mm & _below[blank]).bit_count())) * _m5
            new_h = _t0[new_rk[0]] + _t1[new_rk[1]] + _t2[new_rk[2]]
            best[nb_bytes] = ng
            ngp = bytearray(gp_b)
            ngp[off + dpos] = blank
            ngp[5] = nb; ngp[11] = nb; ngp[17] = nb
            nmk = list(mk)
            nmk[gi] ^= (1 << nb) | (1 << blank)
            cnt += 1
            _push(heap, (ng + new_h, -ng, cnt, ng, nb_bytes, ngp, tuple(new_rk), nmk, nb))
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
