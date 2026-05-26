import os
from functools import lru_cache

import numpy as np
from numba import njit, prange

from src.system.cpu import discover_cpu_topology


F32_P_MC = 256
F32_P_KC = 256
F32_P_NC = 256
F32_E_MC = 128
F32_E_KC = 128
F32_E_NC = 64
F32_MIXED_MC = 128
F32_MIXED_KC = 128
F32_MIXED_NC = 64

F64_P_MC = 256
F64_P_KC = 256
F64_P_NC = 128
F64_E_MC = 64
F64_E_KC = 128
F64_E_NC = 64
F64_MIXED_MC = 64
F64_MIXED_KC = 128
F64_MIXED_NC = 128

F32_P_MR = 4
F32_P_NR = 4
F32_E_MR = 4
F32_E_NR = 4
F32_MIXED_MR = 4
F32_MIXED_NR = 4

F64_P_MR = 2
F64_P_NR = 4
F64_E_MR = 4
F64_E_NR = 4
F64_MIXED_MR = 2
F64_MIXED_NR = 4


@lru_cache(maxsize=1)
def _cpu_kind_by_id() -> dict[int, str]:
    discovered_cpu = discover_cpu_topology()
    return {
        cpu_entry["cpu_id"]: cpu_entry["core_kind"]
        for cpu_entry in discovered_cpu["topology"]
    }


def _selected_affinity_profile() -> str:
    if not hasattr(os, "sched_getaffinity"):
        return "p-nosmt_e_mixed"

    affinity_cpu_ids = set(os.sched_getaffinity(0))
    cpu_kind_by_id = _cpu_kind_by_id()
    selected_core_kinds = {
        cpu_kind_by_id[cpu_id]
        for cpu_id in affinity_cpu_ids
        if cpu_id in cpu_kind_by_id
    }
    sibling_sets = _cpu_sibling_sets_by_id()
    p_smt_selected = any(
        len(affinity_cpu_ids.intersection(sibling_set)) > 1
        for cpu_id, sibling_set in sibling_sets.items()
        if cpu_kind_by_id.get(cpu_id) == "P"
    )

    if selected_core_kinds == {"P"}:
        return "p-smt_only" if p_smt_selected else "p-nosmt_only"
    if selected_core_kinds == {"E"}:
        return "e_only"
    if selected_core_kinds == {"P", "E"}:
        return "p-smt_e_mixed" if p_smt_selected else "p-nosmt_e_mixed"
    return "p-nosmt_e_mixed"


@lru_cache(maxsize=1)
def _cpu_sibling_sets_by_id() -> dict[int, frozenset[int]]:
    discovered_cpu = discover_cpu_topology()
    return {
        cpu_entry["cpu_id"]: frozenset(cpu_entry["sibling_cpu_ids"])
        for cpu_entry in discovered_cpu["topology"]
    }


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _microkernel_4x8_f32(
    a_pack: np.ndarray,
    b_pack: np.ndarray,
    c: np.ndarray,
    i: int,
    j: int,
    k_len: int,
    i_rel: int,
    j_rel: int,
) -> None:
    c00 = c[i + 0, j + 0]
    c01 = c[i + 0, j + 1]
    c02 = c[i + 0, j + 2]
    c03 = c[i + 0, j + 3]
    c04 = c[i + 0, j + 4]
    c05 = c[i + 0, j + 5]
    c06 = c[i + 0, j + 6]
    c07 = c[i + 0, j + 7]

    c10 = c[i + 1, j + 0]
    c11 = c[i + 1, j + 1]
    c12 = c[i + 1, j + 2]
    c13 = c[i + 1, j + 3]
    c14 = c[i + 1, j + 4]
    c15 = c[i + 1, j + 5]
    c16 = c[i + 1, j + 6]
    c17 = c[i + 1, j + 7]

    c20 = c[i + 2, j + 0]
    c21 = c[i + 2, j + 1]
    c22 = c[i + 2, j + 2]
    c23 = c[i + 2, j + 3]
    c24 = c[i + 2, j + 4]
    c25 = c[i + 2, j + 5]
    c26 = c[i + 2, j + 6]
    c27 = c[i + 2, j + 7]

    c30 = c[i + 3, j + 0]
    c31 = c[i + 3, j + 1]
    c32 = c[i + 3, j + 2]
    c33 = c[i + 3, j + 3]
    c34 = c[i + 3, j + 4]
    c35 = c[i + 3, j + 5]
    c36 = c[i + 3, j + 6]
    c37 = c[i + 3, j + 7]

    for k_rel in range(k_len):
        a0 = a_pack[i_rel + 0, k_rel]
        a1 = a_pack[i_rel + 1, k_rel]
        a2 = a_pack[i_rel + 2, k_rel]
        a3 = a_pack[i_rel + 3, k_rel]

        b0 = b_pack[k_rel, j_rel + 0]
        b1 = b_pack[k_rel, j_rel + 1]
        b2 = b_pack[k_rel, j_rel + 2]
        b3 = b_pack[k_rel, j_rel + 3]
        b4 = b_pack[k_rel, j_rel + 4]
        b5 = b_pack[k_rel, j_rel + 5]
        b6 = b_pack[k_rel, j_rel + 6]
        b7 = b_pack[k_rel, j_rel + 7]

        c00 += a0 * b0
        c01 += a0 * b1
        c02 += a0 * b2
        c03 += a0 * b3
        c04 += a0 * b4
        c05 += a0 * b5
        c06 += a0 * b6
        c07 += a0 * b7

        c10 += a1 * b0
        c11 += a1 * b1
        c12 += a1 * b2
        c13 += a1 * b3
        c14 += a1 * b4
        c15 += a1 * b5
        c16 += a1 * b6
        c17 += a1 * b7

        c20 += a2 * b0
        c21 += a2 * b1
        c22 += a2 * b2
        c23 += a2 * b3
        c24 += a2 * b4
        c25 += a2 * b5
        c26 += a2 * b6
        c27 += a2 * b7

        c30 += a3 * b0
        c31 += a3 * b1
        c32 += a3 * b2
        c33 += a3 * b3
        c34 += a3 * b4
        c35 += a3 * b5
        c36 += a3 * b6
        c37 += a3 * b7

    c[i + 0, j + 0] = c00
    c[i + 0, j + 1] = c01
    c[i + 0, j + 2] = c02
    c[i + 0, j + 3] = c03
    c[i + 0, j + 4] = c04
    c[i + 0, j + 5] = c05
    c[i + 0, j + 6] = c06
    c[i + 0, j + 7] = c07

    c[i + 1, j + 0] = c10
    c[i + 1, j + 1] = c11
    c[i + 1, j + 2] = c12
    c[i + 1, j + 3] = c13
    c[i + 1, j + 4] = c14
    c[i + 1, j + 5] = c15
    c[i + 1, j + 6] = c16
    c[i + 1, j + 7] = c17

    c[i + 2, j + 0] = c20
    c[i + 2, j + 1] = c21
    c[i + 2, j + 2] = c22
    c[i + 2, j + 3] = c23
    c[i + 2, j + 4] = c24
    c[i + 2, j + 5] = c25
    c[i + 2, j + 6] = c26
    c[i + 2, j + 7] = c27

    c[i + 3, j + 0] = c30
    c[i + 3, j + 1] = c31
    c[i + 3, j + 2] = c32
    c[i + 3, j + 3] = c33
    c[i + 3, j + 4] = c34
    c[i + 3, j + 5] = c35
    c[i + 3, j + 6] = c36
    c[i + 3, j + 7] = c37


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _microkernel_4x4_f32(
    a_pack: np.ndarray,
    b_pack: np.ndarray,
    c: np.ndarray,
    i: int,
    j: int,
    k_len: int,
    i_rel: int,
    j_rel: int,
) -> None:
    c00 = c[i + 0, j + 0]
    c01 = c[i + 0, j + 1]
    c02 = c[i + 0, j + 2]
    c03 = c[i + 0, j + 3]

    c10 = c[i + 1, j + 0]
    c11 = c[i + 1, j + 1]
    c12 = c[i + 1, j + 2]
    c13 = c[i + 1, j + 3]

    c20 = c[i + 2, j + 0]
    c21 = c[i + 2, j + 1]
    c22 = c[i + 2, j + 2]
    c23 = c[i + 2, j + 3]

    c30 = c[i + 3, j + 0]
    c31 = c[i + 3, j + 1]
    c32 = c[i + 3, j + 2]
    c33 = c[i + 3, j + 3]

    for k_rel in range(k_len):
        a0 = a_pack[i_rel + 0, k_rel]
        a1 = a_pack[i_rel + 1, k_rel]
        a2 = a_pack[i_rel + 2, k_rel]
        a3 = a_pack[i_rel + 3, k_rel]

        b0 = b_pack[k_rel, j_rel + 0]
        b1 = b_pack[k_rel, j_rel + 1]
        b2 = b_pack[k_rel, j_rel + 2]
        b3 = b_pack[k_rel, j_rel + 3]

        c00 += a0 * b0
        c01 += a0 * b1
        c02 += a0 * b2
        c03 += a0 * b3

        c10 += a1 * b0
        c11 += a1 * b1
        c12 += a1 * b2
        c13 += a1 * b3

        c20 += a2 * b0
        c21 += a2 * b1
        c22 += a2 * b2
        c23 += a2 * b3

        c30 += a3 * b0
        c31 += a3 * b1
        c32 += a3 * b2
        c33 += a3 * b3

    c[i + 0, j + 0] = c00
    c[i + 0, j + 1] = c01
    c[i + 0, j + 2] = c02
    c[i + 0, j + 3] = c03

    c[i + 1, j + 0] = c10
    c[i + 1, j + 1] = c11
    c[i + 1, j + 2] = c12
    c[i + 1, j + 3] = c13

    c[i + 2, j + 0] = c20
    c[i + 2, j + 1] = c21
    c[i + 2, j + 2] = c22
    c[i + 2, j + 3] = c23

    c[i + 3, j + 0] = c30
    c[i + 3, j + 1] = c31
    c[i + 3, j + 2] = c32
    c[i + 3, j + 3] = c33


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _microkernel_4x4_f64(
    a_pack: np.ndarray,
    b_pack: np.ndarray,
    c: np.ndarray,
    i: int,
    j: int,
    k_len: int,
    i_rel: int,
    j_rel: int,
) -> None:
    c00 = c[i + 0, j + 0]
    c01 = c[i + 0, j + 1]
    c02 = c[i + 0, j + 2]
    c03 = c[i + 0, j + 3]

    c10 = c[i + 1, j + 0]
    c11 = c[i + 1, j + 1]
    c12 = c[i + 1, j + 2]
    c13 = c[i + 1, j + 3]

    c20 = c[i + 2, j + 0]
    c21 = c[i + 2, j + 1]
    c22 = c[i + 2, j + 2]
    c23 = c[i + 2, j + 3]

    c30 = c[i + 3, j + 0]
    c31 = c[i + 3, j + 1]
    c32 = c[i + 3, j + 2]
    c33 = c[i + 3, j + 3]

    for k_rel in range(k_len):
        a0 = a_pack[i_rel + 0, k_rel]
        a1 = a_pack[i_rel + 1, k_rel]
        a2 = a_pack[i_rel + 2, k_rel]
        a3 = a_pack[i_rel + 3, k_rel]

        b0 = b_pack[k_rel, j_rel + 0]
        b1 = b_pack[k_rel, j_rel + 1]
        b2 = b_pack[k_rel, j_rel + 2]
        b3 = b_pack[k_rel, j_rel + 3]

        c00 += a0 * b0
        c01 += a0 * b1
        c02 += a0 * b2
        c03 += a0 * b3

        c10 += a1 * b0
        c11 += a1 * b1
        c12 += a1 * b2
        c13 += a1 * b3

        c20 += a2 * b0
        c21 += a2 * b1
        c22 += a2 * b2
        c23 += a2 * b3

        c30 += a3 * b0
        c31 += a3 * b1
        c32 += a3 * b2
        c33 += a3 * b3

    c[i + 0, j + 0] = c00
    c[i + 0, j + 1] = c01
    c[i + 0, j + 2] = c02
    c[i + 0, j + 3] = c03

    c[i + 1, j + 0] = c10
    c[i + 1, j + 1] = c11
    c[i + 1, j + 2] = c12
    c[i + 1, j + 3] = c13

    c[i + 2, j + 0] = c20
    c[i + 2, j + 1] = c21
    c[i + 2, j + 2] = c22
    c[i + 2, j + 3] = c23

    c[i + 3, j + 0] = c30
    c[i + 3, j + 1] = c31
    c[i + 3, j + 2] = c32
    c[i + 3, j + 3] = c33


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _microkernel_2x4_f64(
    a_pack: np.ndarray,
    b_pack: np.ndarray,
    c: np.ndarray,
    i: int,
    j: int,
    k_len: int,
    i_rel: int,
    j_rel: int,
) -> None:
    c00 = c[i + 0, j + 0]
    c01 = c[i + 0, j + 1]
    c02 = c[i + 0, j + 2]
    c03 = c[i + 0, j + 3]

    c10 = c[i + 1, j + 0]
    c11 = c[i + 1, j + 1]
    c12 = c[i + 1, j + 2]
    c13 = c[i + 1, j + 3]

    for k_rel in range(k_len):
        a0 = a_pack[i_rel + 0, k_rel]
        a1 = a_pack[i_rel + 1, k_rel]

        b0 = b_pack[k_rel, j_rel + 0]
        b1 = b_pack[k_rel, j_rel + 1]
        b2 = b_pack[k_rel, j_rel + 2]
        b3 = b_pack[k_rel, j_rel + 3]

        c00 += a0 * b0
        c01 += a0 * b1
        c02 += a0 * b2
        c03 += a0 * b3

        c10 += a1 * b0
        c11 += a1 * b1
        c12 += a1 * b2
        c13 += a1 * b3

    c[i + 0, j + 0] = c00
    c[i + 0, j + 1] = c01
    c[i + 0, j + 2] = c02
    c[i + 0, j + 3] = c03

    c[i + 1, j + 0] = c10
    c[i + 1, j + 1] = c11
    c[i + 1, j + 2] = c12
    c[i + 1, j + 3] = c13


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _pack_a_panel_f32(
    a: np.ndarray,
    a_pack: np.ndarray,
    ii: int,
    i_end: int,
    kk: int,
    k_end: int,
) -> None:
    for i in range(ii, i_end):
        i_rel = i - ii
        for k_idx in range(kk, k_end):
            a_pack[i_rel, k_idx - kk] = a[i, k_idx]


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _pack_a_panel_f64(
    a: np.ndarray,
    a_pack: np.ndarray,
    ii: int,
    i_end: int,
    kk: int,
    k_end: int,
) -> None:
    for i in range(ii, i_end):
        i_rel = i - ii
        for k_idx in range(kk, k_end):
            a_pack[i_rel, k_idx - kk] = a[i, k_idx]


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _pack_b_panel_f32(
    b: np.ndarray,
    b_pack: np.ndarray,
    kk: int,
    k_end: int,
    jj: int,
    j_end: int,
) -> None:
    for k_idx in range(kk, k_end):
        k_rel = k_idx - kk
        for j in range(jj, j_end):
            b_pack[k_rel, j - jj] = b[k_idx, j]


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _pack_b_panel_f64(
    b: np.ndarray,
    b_pack: np.ndarray,
    kk: int,
    k_end: int,
    jj: int,
    j_end: int,
) -> None:
    for k_idx in range(kk, k_end):
        k_rel = k_idx - kk
        for j in range(jj, j_end):
            b_pack[k_rel, j - jj] = b[k_idx, j]


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _kernel_f32_p_nosmt(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    m, k = a.shape
    _, n = b.shape
    num_i_blocks = (m + F32_P_MC - 1) // F32_P_MC

    for ii_block in prange(num_i_blocks):
        ii = ii_block * F32_P_MC
        i_end = min(ii + F32_P_MC, m)
        a_pack = np.empty((F32_P_MC, F32_P_KC), dtype=np.float32)
        b_pack = np.empty((F32_P_KC, F32_P_NC), dtype=np.float32)

        for kk in range(0, k, F32_P_KC):
            k_end = min(kk + F32_P_KC, k)
            k_len = k_end - kk
            _pack_a_panel_f32(a, a_pack, ii, i_end, kk, k_end)

            for jj in range(0, n, F32_P_NC):
                j_end = min(jj + F32_P_NC, n)
                _pack_b_panel_f32(b, b_pack, kk, k_end, jj, j_end)
                i_full_end = i_end - ((i_end - ii) % F32_P_MR)
                j_full_end = j_end - ((j_end - jj) % F32_P_NR)
                num_i_tiles = (i_full_end - ii) // F32_P_MR

                for i_tile in range(num_i_tiles):
                    i = ii + i_tile * F32_P_MR
                    i_rel = i - ii
                    for j in range(jj, j_full_end, F32_P_NR):
                        _microkernel_4x4_f32(
                            a_pack,
                            b_pack,
                            c,
                            i,
                            j,
                            k_len,
                            i_rel,
                            j - jj,
                        )

                    for j in range(j_full_end, j_end):
                        for i_inner in range(i, i + F32_P_MR):
                            acc = c[i_inner, j]
                            i_inner_rel = i_inner - ii
                            j_rel = j - jj
                            for k_rel in range(k_len):
                                acc += a_pack[i_inner_rel, k_rel] * b_pack[k_rel, j_rel]
                            c[i_inner, j] = acc

                for i in range(i_full_end, i_end):
                    i_rel = i - ii
                    for j in range(jj, j_end):
                        acc = c[i, j]
                        j_rel = j - jj
                        for k_rel in range(k_len):
                            acc += a_pack[i_rel, k_rel] * b_pack[k_rel, j_rel]
                        c[i, j] = acc


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _kernel_f32_e_only(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    m, k = a.shape
    _, n = b.shape
    num_i_blocks = (m + F32_E_MC - 1) // F32_E_MC

    for ii_block in prange(num_i_blocks):
        ii = ii_block * F32_E_MC
        i_end = min(ii + F32_E_MC, m)
        a_pack = np.empty((F32_E_MC, F32_E_KC), dtype=np.float32)
        b_pack = np.empty((F32_E_KC, F32_E_NC), dtype=np.float32)

        for kk in range(0, k, F32_E_KC):
            k_end = min(kk + F32_E_KC, k)
            k_len = k_end - kk
            _pack_a_panel_f32(a, a_pack, ii, i_end, kk, k_end)

            for jj in range(0, n, F32_E_NC):
                j_end = min(jj + F32_E_NC, n)
                _pack_b_panel_f32(b, b_pack, kk, k_end, jj, j_end)
                i_full_end = i_end - ((i_end - ii) % F32_E_MR)
                j_full_end = j_end - ((j_end - jj) % F32_E_NR)
                num_i_tiles = (i_full_end - ii) // F32_E_MR

                for i_tile in range(num_i_tiles):
                    i = ii + i_tile * F32_E_MR
                    i_rel = i - ii
                    for j in range(jj, j_full_end, F32_E_NR):
                        _microkernel_4x4_f32(
                            a_pack,
                            b_pack,
                            c,
                            i,
                            j,
                            k_len,
                            i_rel,
                            j - jj,
                        )

                    for j in range(j_full_end, j_end):
                        for i_inner in range(i, i + F32_E_MR):
                            acc = c[i_inner, j]
                            i_inner_rel = i_inner - ii
                            j_rel = j - jj
                            for k_rel in range(k_len):
                                acc += a_pack[i_inner_rel, k_rel] * b_pack[k_rel, j_rel]
                            c[i_inner, j] = acc

                for i in range(i_full_end, i_end):
                    i_rel = i - ii
                    for j in range(jj, j_end):
                        acc = c[i, j]
                        j_rel = j - jj
                        for k_rel in range(k_len):
                            acc += a_pack[i_rel, k_rel] * b_pack[k_rel, j_rel]
                        c[i, j] = acc


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _kernel_f32_mixed(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    m, k = a.shape
    _, n = b.shape
    num_i_blocks = (m + F32_MIXED_MC - 1) // F32_MIXED_MC

    for ii_block in prange(num_i_blocks):
        ii = ii_block * F32_MIXED_MC
        i_end = min(ii + F32_MIXED_MC, m)
        a_pack = np.empty((F32_MIXED_MC, F32_MIXED_KC), dtype=np.float32)
        b_pack = np.empty((F32_MIXED_KC, F32_MIXED_NC), dtype=np.float32)

        for kk in range(0, k, F32_MIXED_KC):
            k_end = min(kk + F32_MIXED_KC, k)
            k_len = k_end - kk
            _pack_a_panel_f32(a, a_pack, ii, i_end, kk, k_end)

            for jj in range(0, n, F32_MIXED_NC):
                j_end = min(jj + F32_MIXED_NC, n)
                _pack_b_panel_f32(b, b_pack, kk, k_end, jj, j_end)
                i_full_end = i_end - ((i_end - ii) % F32_MIXED_MR)
                j_full_end = j_end - ((j_end - jj) % F32_MIXED_NR)
                num_i_tiles = (i_full_end - ii) // F32_MIXED_MR

                for i_tile in range(num_i_tiles):
                    i = ii + i_tile * F32_MIXED_MR
                    i_rel = i - ii
                    for j in range(jj, j_full_end, F32_MIXED_NR):
                        _microkernel_4x4_f32(
                            a_pack,
                            b_pack,
                            c,
                            i,
                            j,
                            k_len,
                            i_rel,
                            j - jj,
                        )

                    for j in range(j_full_end, j_end):
                        for i_inner in range(i, i + F32_MIXED_MR):
                            acc = c[i_inner, j]
                            i_inner_rel = i_inner - ii
                            j_rel = j - jj
                            for k_rel in range(k_len):
                                acc += a_pack[i_inner_rel, k_rel] * b_pack[k_rel, j_rel]
                            c[i_inner, j] = acc

                for i in range(i_full_end, i_end):
                    i_rel = i - ii
                    for j in range(jj, j_end):
                        acc = c[i, j]
                        j_rel = j - jj
                        for k_rel in range(k_len):
                            acc += a_pack[i_rel, k_rel] * b_pack[k_rel, j_rel]
                        c[i, j] = acc


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _kernel_f64_p_nosmt(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    m, k = a.shape
    _, n = b.shape
    num_i_blocks = (m + F64_P_MC - 1) // F64_P_MC

    for ii_block in prange(num_i_blocks):
        ii = ii_block * F64_P_MC
        i_end = min(ii + F64_P_MC, m)
        a_pack = np.empty((F64_P_MC, F64_P_KC), dtype=np.float64)
        b_pack = np.empty((F64_P_KC, F64_P_NC), dtype=np.float64)

        for kk in range(0, k, F64_P_KC):
            k_end = min(kk + F64_P_KC, k)
            k_len = k_end - kk
            _pack_a_panel_f64(a, a_pack, ii, i_end, kk, k_end)

            for jj in range(0, n, F64_P_NC):
                j_end = min(jj + F64_P_NC, n)
                _pack_b_panel_f64(b, b_pack, kk, k_end, jj, j_end)
                i_full_end = i_end - ((i_end - ii) % F64_P_MR)
                j_full_end = j_end - ((j_end - jj) % F64_P_NR)
                num_i_tiles = (i_full_end - ii) // F64_P_MR

                for i_tile in range(num_i_tiles):
                    i = ii + i_tile * F64_P_MR
                    i_rel = i - ii
                    for j in range(jj, j_full_end, F64_P_NR):
                        _microkernel_2x4_f64(
                            a_pack,
                            b_pack,
                            c,
                            i,
                            j,
                            k_len,
                            i_rel,
                            j - jj,
                        )

                    for j in range(j_full_end, j_end):
                        for i_inner in range(i, i + F64_P_MR):
                            acc = c[i_inner, j]
                            i_inner_rel = i_inner - ii
                            j_rel = j - jj
                            for k_rel in range(k_len):
                                acc += a_pack[i_inner_rel, k_rel] * b_pack[k_rel, j_rel]
                            c[i_inner, j] = acc

                for i in range(i_full_end, i_end):
                    i_rel = i - ii
                    for j in range(jj, j_end):
                        acc = c[i, j]
                        j_rel = j - jj
                        for k_rel in range(k_len):
                            acc += a_pack[i_rel, k_rel] * b_pack[k_rel, j_rel]
                        c[i, j] = acc


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _kernel_f64_e_only(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    m, k = a.shape
    _, n = b.shape
    num_i_blocks = (m + F64_E_MC - 1) // F64_E_MC

    for ii_block in prange(num_i_blocks):
        ii = ii_block * F64_E_MC
        i_end = min(ii + F64_E_MC, m)
        a_pack = np.empty((F64_E_MC, F64_E_KC), dtype=np.float64)
        b_pack = np.empty((F64_E_KC, F64_E_NC), dtype=np.float64)

        for kk in range(0, k, F64_E_KC):
            k_end = min(kk + F64_E_KC, k)
            k_len = k_end - kk
            _pack_a_panel_f64(a, a_pack, ii, i_end, kk, k_end)

            for jj in range(0, n, F64_E_NC):
                j_end = min(jj + F64_E_NC, n)
                _pack_b_panel_f64(b, b_pack, kk, k_end, jj, j_end)
                i_full_end = i_end - ((i_end - ii) % F64_E_MR)
                j_full_end = j_end - ((j_end - jj) % F64_E_NR)
                num_i_tiles = (i_full_end - ii) // F64_E_MR

                for i_tile in range(num_i_tiles):
                    i = ii + i_tile * F64_E_MR
                    i_rel = i - ii
                    for j in range(jj, j_full_end, F64_E_NR):
                        _microkernel_4x4_f64(
                            a_pack,
                            b_pack,
                            c,
                            i,
                            j,
                            k_len,
                            i_rel,
                            j - jj,
                        )

                    for j in range(j_full_end, j_end):
                        for i_inner in range(i, i + F64_E_MR):
                            acc = c[i_inner, j]
                            i_inner_rel = i_inner - ii
                            j_rel = j - jj
                            for k_rel in range(k_len):
                                acc += a_pack[i_inner_rel, k_rel] * b_pack[k_rel, j_rel]
                            c[i_inner, j] = acc

                for i in range(i_full_end, i_end):
                    i_rel = i - ii
                    for j in range(jj, j_end):
                        acc = c[i, j]
                        j_rel = j - jj
                        for k_rel in range(k_len):
                            acc += a_pack[i_rel, k_rel] * b_pack[k_rel, j_rel]
                        c[i, j] = acc


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _kernel_f64_mixed(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    m, k = a.shape
    _, n = b.shape
    num_i_blocks = (m + F64_MIXED_MC - 1) // F64_MIXED_MC

    for ii_block in prange(num_i_blocks):
        ii = ii_block * F64_MIXED_MC
        i_end = min(ii + F64_MIXED_MC, m)
        a_pack = np.empty((F64_MIXED_MC, F64_MIXED_KC), dtype=np.float64)
        b_pack = np.empty((F64_MIXED_KC, F64_MIXED_NC), dtype=np.float64)

        for kk in range(0, k, F64_MIXED_KC):
            k_end = min(kk + F64_MIXED_KC, k)
            k_len = k_end - kk
            _pack_a_panel_f64(a, a_pack, ii, i_end, kk, k_end)

            for jj in range(0, n, F64_MIXED_NC):
                j_end = min(jj + F64_MIXED_NC, n)
                _pack_b_panel_f64(b, b_pack, kk, k_end, jj, j_end)
                i_full_end = i_end - ((i_end - ii) % F64_MIXED_MR)
                j_full_end = j_end - ((j_end - jj) % F64_MIXED_NR)
                num_i_tiles = (i_full_end - ii) // F64_MIXED_MR

                for i_tile in range(num_i_tiles):
                    i = ii + i_tile * F64_MIXED_MR
                    i_rel = i - ii
                    for j in range(jj, j_full_end, F64_MIXED_NR):
                        _microkernel_2x4_f64(
                            a_pack,
                            b_pack,
                            c,
                            i,
                            j,
                            k_len,
                            i_rel,
                            j - jj,
                        )

                    for j in range(j_full_end, j_end):
                        for i_inner in range(i, i + F64_MIXED_MR):
                            acc = c[i_inner, j]
                            i_inner_rel = i_inner - ii
                            j_rel = j - jj
                            for k_rel in range(k_len):
                                acc += a_pack[i_inner_rel, k_rel] * b_pack[k_rel, j_rel]
                            c[i_inner, j] = acc

                for i in range(i_full_end, i_end):
                    i_rel = i - ii
                    for j in range(jj, j_end):
                        acc = c[i, j]
                        j_rel = j - jj
                        for k_rel in range(k_len):
                            acc += a_pack[i_rel, k_rel] * b_pack[k_rel, j_rel]
                        c[i, j] = acc


def prepare_numba_optimized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> None:
    from src.methods.python.numba_asm import ensure_numba_assembly_report_current

    warmup_rows = min(4, a.shape[0])
    warmup_k = min(8, a.shape[1])
    warmup_cols = min(8, b.shape[1])
    warmup_a = a[:warmup_rows, :warmup_k]
    warmup_b = b[:warmup_k, :warmup_cols]
    warmup_c = c[:warmup_rows, :warmup_cols]
    warmup_c.fill(0)
    run_numba_optimized(warmup_a, warmup_b, warmup_c)
    ensure_numba_assembly_report_current()


def run_numba_optimized(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    affinity_profile = _selected_affinity_profile()

    if a.dtype == np.float32:
        if affinity_profile in {"p-nosmt_only", "p-smt_only"}:
            _kernel_f32_p_nosmt(a, b, c)
        elif affinity_profile == "e_only":
            _kernel_f32_e_only(a, b, c)
        else:
            _kernel_f32_mixed(a, b, c)
    elif a.dtype == np.float64:
        if affinity_profile in {"p-nosmt_only", "p-smt_only"}:
            _kernel_f64_p_nosmt(a, b, c)
        elif affinity_profile == "e_only":
            _kernel_f64_e_only(a, b, c)
        else:
            _kernel_f64_mixed(a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for numba_optimized.")
