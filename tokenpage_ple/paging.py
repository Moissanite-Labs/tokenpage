# SPDX-License-Identifier: MIT
"""Virtual-page PLE remapping (L0/L1/L2_pure/L2_plus) and N-Gram-Major TokenPage layout.

Maps logical script/domain code-pages onto physical 4 KiB / 64 KiB OS virtual-memory
pages via exact bijective permutations over token IDs (for unigram embed_tokens tables)
and N-Gram-Major domain-grouped directories (for Qwen4's 16-head prime-hashed n-gram
Per-Layer Embedding table).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .linguistic_grouping import CODE_PAGES, require_exact_int, require_ok

# Exact 16 coprime prime moduli for Qwen/Qwen4-35B-A3B Layer-2 PLE
# Heads 0..7: 2-gram heads; Heads 8..15: 3-gram heads
QWEN4_16_HEAD_PRIMES: Tuple[int, ...] = (
    10000019, 10000079, 10000103, 10000121,
    10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253,
    10000261, 10000271, 10000303, 10000339,
)


def verify_bijection(perm: Sequence[int], n: int) -> None:
    """Fail-closed check that perm is an exact bijection on {0, ..., n - 1}."""
    require_exact_int(n, "BIJ_N_TYPE", "n")
    require_ok(n > 0, "BIJ_N_POS", "n must be > 0")
    require_ok(len(perm) == n, "PERM_LEN", f"len {len(perm)} != {n}")
    seen = bytearray(n)
    for tid, slot in enumerate(perm):
        require_ok(type(slot) is int and 0 <= slot < n, "PERM_RANGE", f"bad slot {slot!r} at tid {tid}")
        require_ok(seen[slot] == 0, "PERM_DUP", f"duplicate slot {slot} at tid {tid}")
        seen[slot] = 1


def _order_to_perm(order: Sequence[int], vocab_size: int) -> List[int]:
    require_ok(len(order) == vocab_size, "ORDER_LEN", f"order len {len(order)} != {vocab_size}")
    perm = [0] * vocab_size
    for slot, tid in enumerate(order):
        require_ok(type(tid) is int and 0 <= tid < vocab_size, "ORDER_TID", f"bad tid {tid!r}")
        perm[tid] = slot
    verify_bijection(perm, vocab_size)
    return perm


def build_l0_native(vocab_size: int) -> List[int]:
    """L0: Identity native BPE token-ID ordering."""
    perm = list(range(vocab_size))
    verify_bijection(perm, vocab_size)
    return perm


def build_l1_zipf(vocab_size: int, cal_counts: Mapping[int, int]) -> List[int]:
    """L1: Pure calibration Zipf frequency ordering with deterministic tid tie-break."""
    order = sorted(range(vocab_size), key=lambda tid: (-int(cal_counts.get(tid, 0)), tid))
    return _order_to_perm(order, vocab_size)


def build_l2_pure_cluster(
    vocab_size: int,
    cp_clusters: Mapping[str, Mapping[str, Sequence[int]]],
    cal_counts: Mapping[int, int] | None = None,
) -> List[int]:
    """L2_pure: Strict code-page -> morphological cluster -> frequency/tid ordering."""
    counts = cal_counts or {}
    order: List[int] = []
    for cp in CODE_PAGES:
        cl_map = cp_clusters.get(cp, {})
        sorted_clusters = sorted(
            cl_map.items(),
            key=lambda kv: (-sum(int(counts.get(t, 0)) for t in kv[1]), min(kv[1]), kv[0]),
        )
        for _, tids in sorted_clusters:
            order.extend(sorted(tids, key=lambda t: (-int(counts.get(t, 0)), t)))
    return _order_to_perm(order, vocab_size)


def build_l2_plus_tiered(
    vocab_size: int,
    cp_clusters: Mapping[str, Mapping[str, Sequence[int]]],
    cluster_of: Sequence[str],
    cal_counts: Mapping[int, int],
    cal_dom_presence: Mapping[int, Sequence[str] | set[str]],
    *,
    bpe_head_per_codepage: int = 512,
) -> List[int]:
    """L2_plus_tiered: Shared-syntax hot core -> per-code-page hot head -> morphological tail.

    Eliminates 4 KiB cold-sibling page dilution while preserving 64 KiB domain and
    morphological cluster locality.
    """
    require_exact_int(bpe_head_per_codepage, "BPE_HEAD_TYPE", "bpe_head_per_codepage")
    require_ok(bpe_head_per_codepage >= 0, "BPE_HEAD_NEG", "bpe_head_per_codepage must be >= 0")

    shared_hot = sorted(
        (tid for tid, doms in cal_dom_presence.items() if len(doms) >= 2),
        key=lambda t: (-int(cal_counts.get(t, 0)), t),
    )
    placed = set(shared_hot)
    order: List[int] = list(shared_hot)

    for cp in CODE_PAGES:
        cl_map = cp_clusters.get(cp, {})
        cp_rem = [t for tids in cl_map.values() for t in tids if t not in placed]
        cp_cal_hot = sorted(
            (t for t in cp_rem if int(cal_counts.get(t, 0)) > 0),
            key=lambda t: (-int(cal_counts.get(t, 0)), t),
        )
        placed.update(cp_cal_hot)
        order.extend(cp_cal_hot)

        cp_unseen = sorted(t for t in cp_rem if t not in placed)
        head_cut = min(bpe_head_per_codepage, len(cp_unseen))
        cp_bpe_head = cp_unseen[:head_cut]
        placed.update(cp_bpe_head)
        order.extend(cp_bpe_head)

        tail_clusters: Dict[str, List[int]] = defaultdict(list)
        for t in cp_unseen[head_cut:]:
            tail_clusters[cluster_of[t]].append(t)
        for _, tids in sorted(tail_clusters.items(), key=lambda kv: (min(kv[1]), kv[0])):
            t_sorted = sorted(tids)
            placed.update(t_sorted)
            order.extend(t_sorted)

    return _order_to_perm(order, vocab_size)


def build_l2_plus_bpe_tiered(
    vocab_size: int,
    cp_clusters: Mapping[str, Mapping[str, Sequence[int]]],
    cluster_of: Sequence[str],
    *,
    global_bpe_core: int = 2048,
    bpe_head_per_codepage: int = 512,
) -> List[int]:
    """Pure-tokenizer corpus-free L2_plus tiered bijection (reproducible from tokenizer.json alone)."""
    require_exact_int(global_bpe_core, "CORE_TYPE", "global_bpe_core")
    require_exact_int(bpe_head_per_codepage, "HEAD_TYPE", "bpe_head_per_codepage")
    require_ok(global_bpe_core >= 0 and bpe_head_per_codepage >= 0, "TIER_NEG", "tier sizes must be >= 0")

    core_cut = min(global_bpe_core, vocab_size)
    order: List[int] = list(range(core_cut))
    placed = set(order)

    for cp in CODE_PAGES:
        cl_map = cp_clusters.get(cp, {})
        cp_rem = sorted(t for tids in cl_map.values() for t in tids if t not in placed)
        head_cut = min(bpe_head_per_codepage, len(cp_rem))
        cp_head = cp_rem[:head_cut]
        placed.update(cp_head)
        order.extend(cp_head)

        tail_clusters: Dict[str, List[int]] = defaultdict(list)
        for t in cp_rem[head_cut:]:
            tail_clusters[cluster_of[t]].append(t)
        for _, tids in sorted(tail_clusters.items(), key=lambda kv: (min(kv[1]), kv[0])):
            t_sorted = sorted(tids)
            placed.update(t_sorted)
            order.extend(t_sorted)

    return _order_to_perm(order, vocab_size)


def count_pages_touched(
    token_ids: Sequence[int],
    perm: Sequence[int],
    row_bytes: int,
    page_bytes: int,
) -> int:
    """Count distinct virtual memory pages touched by a token sequence under permutation perm."""
    require_exact_int(row_bytes, "ROW_BYTES_TYPE", "row_bytes")
    require_exact_int(page_bytes, "PAGE_BYTES_TYPE", "page_bytes")
    require_ok(row_bytes > 0 and page_bytes > 0, "PAGE_DIM_POS", "row_bytes and page_bytes must be > 0")
    return len({(perm[tid] * row_bytes) // page_bytes for tid in token_ids})


def qwen4_ngram_hash(tokens: Tuple[int, ...], head_idx: int, prime: int) -> int:
    """Deterministic prime-hashed bucket index matching Qwen4 2-gram / 3-gram PLE heads."""
    require_ok(len(tokens) in (2, 3), "NGRAM_ORDER", f"expected bigram or trigram, got len={len(tokens)}")
    require_exact_int(head_idx, "HEAD_IDX_TYPE", "head_idx")
    require_exact_int(prime, "PRIME_TYPE", "prime")
    require_ok(prime > 0, "PRIME_POS", "prime must be > 0")
    m0 = 1315423911 + 2654435761 * (head_idx + 1)
    m1 = 2246822519 + 3266489917 * (head_idx + 1)
    m2 = 374761393 + 668265263 * (head_idx + 1)
    if len(tokens) == 2:
        return (m0 * (tokens[0] + 1) + m1 * (tokens[1] + 1)) % prime
    return (m0 * (tokens[0] + 1) + m1 * (tokens[1] + 1) + m2 * (tokens[2] + 1)) % prime


def build_ngram_major_tokenpage_directory(
    cal_sequences: Sequence[Sequence[int]],
    codepage_of: Sequence[str],
    cluster_of: Sequence[str],
    *,
    max_bigrams: int = 65536,
    max_trigrams: int = 65536,
) -> Dict[str, Any]:
    """Pack active bigrams and trigrams into contiguous N-Gram-Major domain TokenPage slots.

    All 8 bigram heads (or 8 trigram heads) of a calibration-observed n-gram are co-located
    into one contiguous 272-byte (D4 2.125 bpw) or 528-byte (E8 4.125 bpw) block ordered by
    head-token code-page -> morphological cluster -> descending frequency.
    """
    require_exact_int(max_bigrams, "MAX_BI_TYPE", "max_bigrams")
    require_exact_int(max_trigrams, "MAX_TRI_TYPE", "max_trigrams")
    require_ok(max_bigrams >= 0 and max_trigrams >= 0, "MAX_NGRAM_NEG", "max_bigrams/max_trigrams must be >= 0")

    bi_counts: Counter[Tuple[int, int]] = Counter()
    tri_counts: Counter[Tuple[int, int, int]] = Counter()
    for seq in cal_sequences:
        n = len(seq)
        for i in range(1, n):
            bi_counts[(int(seq[i - 1]), int(seq[i]))] += 1
            if i >= 2:
                tri_counts[(int(seq[i - 2]), int(seq[i - 1]), int(seq[i]))] += 1

    top_bi = sorted(bi_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_bigrams]
    top_tri = sorted(tri_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_trigrams]

    cp_rank = {cp: i for i, cp in enumerate(CODE_PAGES)}

    def _assign_slots(items: List[Tuple[Tuple[int, ...], int]]) -> Dict[Tuple[int, ...], int]:
        ordered = sorted(
            items,
            key=lambda kv: (
                cp_rank.get(codepage_of[kv[0][-1]], 99),
                cluster_of[kv[0][-1]],
                -kv[1],
                kv[0],
            ),
        )
        return {ng: slot for slot, (ng, _cnt) in enumerate(ordered)}

    bi_slot = _assign_slots(top_bi)
    tri_slot = _assign_slots(top_tri)
    return {
        "bigram_slots": bi_slot,
        "trigram_slots": tri_slot,
        "num_bigrams": len(bi_slot),
        "num_trigrams": len(tri_slot),
    }


def eval_ngram_page_locality(
    eval_sequence: Sequence[int],
    directory: Mapping[str, Any],
    *,
    head_row_bytes: int = 34,
    page_bytes: int = 4096,
    primes: Sequence[int] = QWEN4_16_HEAD_PRIMES,
) -> Dict[str, Any]:
    """Compare raw Head-Major prime-hashed 4 KiB page touches vs N-Gram-Major TokenPage blocks."""
    require_ok(len(primes) == 16, "PRIMES_LEN", f"expected 16 primes, got {len(primes)}")
    require_exact_int(head_row_bytes, "HEAD_ROW_TYPE", "head_row_bytes")
    require_exact_int(page_bytes, "PAGE_BYTES_TYPE", "page_bytes")
    require_ok(head_row_bytes > 0 and page_bytes > 0, "PAGE_DIM_POS", "bytes must be > 0")

    bi_slots: Mapping[Tuple[int, int], int] = directory["bigram_slots"]
    tri_slots: Mapping[Tuple[int, int, int], int] = directory["trigram_slots"]
    block_bytes = 8 * head_row_bytes

    raw_all_pages: set[Tuple[int, int]] = set()
    raw_covered_pages: set[Tuple[int, int]] = set()
    tp_covered_pages: set[Tuple[str, int]] = set()

    bi_total = 0
    bi_hits = 0
    tri_total = 0
    tri_hits = 0

    n = len(eval_sequence)
    for i in range(1, n):
        bg = (int(eval_sequence[i - 1]), int(eval_sequence[i]))
        bi_total += 1
        in_bi = bg in bi_slots
        if in_bi:
            bi_hits += 1
            tp_covered_pages.add(("bi", (bi_slots[bg] * block_bytes) // page_bytes))
        for h in range(8):
            pg = (h, (qwen4_ngram_hash(bg, h, int(primes[h])) * head_row_bytes) // page_bytes)
            raw_all_pages.add(pg)
            if in_bi:
                raw_covered_pages.add(pg)

        if i >= 2:
            tg = (int(eval_sequence[i - 2]), int(eval_sequence[i - 1]), int(eval_sequence[i]))
            tri_total += 1
            in_tri = tg in tri_slots
            if in_tri:
                tri_hits += 1
                tp_covered_pages.add(("tri", (tri_slots[tg] * block_bytes) // page_bytes))
            for h in range(8, 16):
                pg = (h, (qwen4_ngram_hash(tg, h, int(primes[h])) * head_row_bytes) // page_bytes)
                raw_all_pages.add(pg)
                if in_tri:
                    raw_covered_pages.add(pg)

    raw_cov_n = len(raw_covered_pages)
    tp_cov_n = len(tp_covered_pages)
    reduction_x = (float(raw_cov_n) / float(tp_cov_n)) if tp_cov_n > 0 else 1.0
    return {
        "raw_all_pages": len(raw_all_pages),
        "raw_covered_pages": raw_cov_n,
        "tokenpage_covered_pages": tp_cov_n,
        "covered_page_reduction_x": round(reduction_x, 3),
        "bigram_hit_rate_pct": round(100.0 * bi_hits / max(1, bi_total), 2),
        "trigram_hit_rate_pct": round(100.0 * tri_hits / max(1, tri_total), 2),
    }
