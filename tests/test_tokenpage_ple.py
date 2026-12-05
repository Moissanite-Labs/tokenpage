#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic unit, parity, and adversarial negative-control tests for tokenpage_ple.

Zero bare asserts (compatible with python3 -I -B, -I -O -B, and -I -B -W error).
"""

from __future__ import annotations

import ast
from fractions import Fraction
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokenpage_ple.linguistic_grouping import (  # noqa: E402
    CODE_PAGES,
    TokGroupError,
    classify_qwen4_token,
    dotless_rasm_ar,
    enforce_zero_numerology_policy,
    extract_qwen4_vocab_clusters,
    gpt2_unicode_to_bytes,
    light_stem_ar,
    light_stem_latin,
    load_json_strict,
    to_rasm_ar,
)
from tokenpage_ple.paging import (  # noqa: E402
    QWEN4_16_HEAD_PRIMES,
    build_l0_native,
    build_l1_zipf,
    build_l2_plus_bpe_tiered,
    build_l2_plus_tiered,
    build_l2_pure_cluster,
    build_ngram_major_tokenpage_directory,
    count_pages_touched,
    eval_ngram_page_locality,
    qwen4_ngram_hash,
    verify_bijection,
)
from tokenpage_ple.slqw4ple import (  # noqa: E402
    CENTROID_DISABLED_ID,
    PLE_FLAG_GL_WHITENED,
    PLE_FLAG_HAS_CENTROID_RESIDUAL,
    PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE,
    PLE_FLAG_HAS_TOKENPAGE_INDIRECTION,
    PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
    PLE_MODE_FULLRANK_GL_ZIPF,
    PLE_PROJ_DTYPE_E8_4P125BPW,
    PLE_PROJ_DTYPE_MXFP8_8P25BPW,
    SLQW4PLE_HEADER_BYTES,
    TIER_D4_64PT_1P5B,
    TIER_D4_SHIFT256_2B,
    TIER_E8_4B,
    TIER_GPU_HOT_D4,
    PLEOptHeaderV4,
    apply_gl_whitening_heads,
    build_d4_axis_shell,
    build_d4_dual_half_shell,
    build_d4_root_shell,
    build_d4_second_shell,
    build_d4_shifted_256_ball,
    compute_b2_pro_ple_budget_exact,
    compute_cluster_r2_adj,
    compute_nullmodem_residual_accounting,
    decide_centroid_gate,
    encode_decode_centroid_residual_block,
    exact_check_cubic_and_design,
    pack_slqw4_ple_descriptor,
    quantize_d4_codebook_opt,
    quantize_mxfp8_proj,
    rle_decode_u16,
    rle_encode_u16,
    unpack_slqw4_ple_descriptor,
)


def _load_script_module(rel_path: str, mod_name: str):
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestTokenPagePLE(unittest.TestCase):
    def test_01_source_hygiene_zero_asserts_lf_only(self) -> None:
        targets = [
            REPO_ROOT / "tokenpage_ple" / "__init__.py",
            REPO_ROOT / "tokenpage_ple" / "linguistic_grouping.py",
            REPO_ROOT / "tokenpage_ple" / "paging.py",
            REPO_ROOT / "tokenpage_ple" / "slqw4ple.py",
            REPO_ROOT / "scripts" / "build_qwen4_clusters.py",
            REPO_ROOT / "scripts" / "diagnose_real_qwen4_ple.py",
            REPO_ROOT / "tests" / "test_tokenpage_ple.py",
        ]
        for p in targets:
            self.assertTrue(p.is_file(), f"missing {p}")
            raw = p.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte in {p}")
            tree = ast.parse(raw.decode("utf-8"), filename=str(p))
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.Assert, f"bare assert in {p}:{getattr(node, 'lineno', 0)}")

    def test_02_exact_d4_spherical_designs_and_z1_negative_control(self) -> None:
        # D4 root shell (24) & second shell (24): exact S^3 5-designs
        roots = [tuple(Fraction(c, 1) for c in v) for v in build_d4_root_shell()]
        chk_r = exact_check_cubic_and_design(roots, norm_sq=Fraction(2, 1))
        self.assertEqual(chk_r["count"], 24)
        self.assertEqual(chk_r["max_abs_d1"], "0/1")
        self.assertEqual(chk_r["max_abs_d3"], "0/1")
        self.assertTrue(chk_r["d2_isotropic"])
        self.assertTrue(chk_r["is_exact_s3_5_design"])

        # Shifted D4+(1/2)^4 ball ||y||^2 <= 9: exact 256 vectors, D1=D3=0, D2=432*I_4
        ball256 = build_d4_shifted_256_ball()
        chk_256 = exact_check_cubic_and_design(ball256)
        self.assertEqual(chk_256["count"], 256)
        self.assertEqual(chk_256["max_abs_d1"], "0/1")
        self.assertEqual(chk_256["max_abs_d3"], "0/1")
        self.assertEqual(chk_256["d2_diag"], "432/1")
        self.assertTrue(chk_256["d2_isotropic"])
        self.assertEqual(chk_256["shell_norm_sq_counts"], {"1": 8, "3": 32, "5": 48, "7": 64, "9": 104})

        # 64-point 3-shell and 32-point 2-shell codebooks: exact D^3 = 0
        cb64 = (
            list(build_d4_dual_half_shell())
            + roots
            + [tuple(Fraction(c, 1) for c in v) for v in build_d4_second_shell()]
        )
        chk_64 = exact_check_cubic_and_design(cb64)
        self.assertEqual(chk_64["count"], 64)
        self.assertEqual(chk_64["max_abs_d3"], "0/1")
        self.assertEqual(chk_64["d2_diag"], "40/1")

        cb32 = [tuple(Fraction(c, 1) for c in v) for v in build_d4_axis_shell()] + roots
        chk_32 = exact_check_cubic_and_design(cb32)
        self.assertEqual(chk_32["count"], 32)
        self.assertEqual(chk_32["max_abs_d3"], "0/1")
        self.assertEqual(chk_32["d2_diag"], "14/1")

        # Domain-valid negative control: asymmetric Z^1 INT4 [-8..7] has exact cubic bias -512 != 0
        z1_cubic_sum = sum(k ** 3 for k in range(-8, 8))
        self.assertEqual(z1_cubic_sum, -512)

    def test_03_slqw4ple_64bit_abi_and_128b_header_controls(self) -> None:
        cases = [
            (TIER_GPU_HOT_D4, 0, 0, 0),
            (TIER_E8_4B, 123456, 4096, 987654),
            (TIER_D4_SHIFT256_2B, (1 << 22) - 1, CENTROID_DISABLED_ID, (1 << 24) - 1),
            (TIER_D4_64PT_1P5B, 42, 65534, 17),
        ]
        for tier, pg, cid, slot in cases:
            word = pack_slqw4_ple_descriptor(tier, pg, cid, slot)
            self.assertEqual(unpack_slqw4_ple_descriptor(word), (tier, pg, cid, slot))

        # Adversarial negative controls on descriptor bit-widths and bool-vs-int
        with self.assertRaises(TokGroupError) as c1:
            pack_slqw4_ple_descriptor(4, 0, 0, 0)
        self.assertEqual(c1.exception.code, "ABI_TIER_RANGE")

        with self.assertRaises(TokGroupError) as c2:
            pack_slqw4_ple_descriptor(True, 0, 0, 0)  # type: ignore[arg-type]
        self.assertEqual(c2.exception.code, "ABI_TIER_TYPE")

        with self.assertRaises(TokGroupError) as c3:
            pack_slqw4_ple_descriptor(0, 1 << 22, 0, 0)
        self.assertEqual(c3.exception.code, "ABI_PAGE_RANGE")

        with self.assertRaises(TokGroupError) as c4:
            pack_slqw4_ple_descriptor(0, 0, 1 << 16, 0)
        self.assertEqual(c4.exception.code, "ABI_CENTROID_RANGE")

        with self.assertRaises(TokGroupError) as c5:
            pack_slqw4_ple_descriptor(0, 0, 0, 1 << 24)
        self.assertEqual(c5.exception.code, "ABI_SLOT_RANGE")

        # 128-byte PLEOptHeaderV4 pack/unpack parity
        hdr = PLEOptHeaderV4(
            ple_mode=PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
            active_head_dim=128,
            ple_proj_dtype=PLE_PROJ_DTYPE_MXFP8_8P25BPW,
            indirection_flags=(
                PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE
                | PLE_FLAG_HAS_TOKENPAGE_INDIRECTION
                | PLE_FLAG_HAS_CENTROID_RESIDUAL
                | PLE_FLAG_GL_WHITENED
            ),
            num_centroids=16384,
            num_descriptors=248320,
            payload_bytes=4_109_257_472,
            payload_crc32=0x12345678,
            payload_sha256=bytes(range(32)),
        )
        raw = hdr.to_bytes()
        self.assertEqual(len(raw), SLQW4PLE_HEADER_BYTES)
        parsed = PLEOptHeaderV4.from_bytes(raw)
        self.assertEqual(parsed, hdr)

        # Negative control: GL whitening without MXFP8 key/value_proj MUST fail closed
        with self.assertRaises(TokGroupError) as c6:
            PLEOptHeaderV4(
                ple_mode=PLE_MODE_FULLRANK_GL_ZIPF,
                ple_proj_dtype=PLE_PROJ_DTYPE_E8_4P125BPW,
                indirection_flags=PLE_FLAG_GL_WHITENED,
            )
        self.assertEqual(c6.exception.code, "PLE_GL_REQUIRES_MXFP8_PROJ")

        # Negative control: single bit flip in header triggers CRC mismatch
        corrupted = bytearray(raw)
        corrupted[16] ^= 0x01
        with self.assertRaises(TokGroupError) as c7:
            PLEOptHeaderV4.from_bytes(bytes(corrupted))
        self.assertEqual(c7.exception.code, "PLE_HDR_CRC_MISMATCH")

        # Negative control: bad magic fails closed
        bad_magic = b"BADMAGIC" + raw[8:]
        with self.assertRaises(TokGroupError) as c8:
            PLEOptHeaderV4.from_bytes(bad_magic)
        self.assertEqual(c8.exception.code, "PLE_HDR_BAD_MAGIC")

    def test_04_bayt_al_hikma_clustering_homography_and_paging_bijections(self) -> None:
        # Arabic pointed vs dotless rasm homography audit (bint vs bayt collide when dotless)
        self.assertNotEqual(to_rasm_ar("بنت"), to_rasm_ar("بيت"))
        self.assertEqual(dotless_rasm_ar("بنت"), dotless_rasm_ar("بيت"))
        self.assertEqual(light_stem_ar("والعلم"), light_stem_ar("علم"))
        self.assertEqual(light_stem_ar("العلم"), light_stem_ar("علم"))
        self.assertEqual(light_stem_latin("computing"), light_stem_latin("computed"))

        # Forbidden numerology negative control
        with self.assertRaises(TokGroupError) as ctx:
            enforce_zero_numerology_policy(["clean_feature", "abjad_score"])
        self.assertEqual(ctx.exception.code, "FORBIDDEN_NUMEROLOGY_FEATURE")

        # Synthetic mini-vocab cluster extraction + L0/L1/L2_pure/L2_plus bijections
        b2u = {b: ch for ch, b in gpt2_unicode_to_bytes().items()}
        toks = [
            b"compute", b"computing", b"computed", b"computer",
            b"def", b"define_fn", b"struct_x", b"return",
            b"\\sum", b"1234", b"theorem", b"+=",
            "كتاب".encode("utf-8"), "الكتاب".encode("utf-8"), "بنت".encode("utf-8"), "بيت".encode("utf-8"),
            "中国".encode("utf-8"), "中文".encode("utf-8"),
            "über".encode("utf-8"), b" ",
        ]
        vocab = {"".join(b2u[b] for b in t): i for i, t in enumerate(toks)}
        ext = extract_qwen4_vocab_clusters(vocab, {20: "<|endoftext|>"}, vocab_size=22, base_bpe_count=20)
        self.assertEqual(ext["vocab_size"], 22)
        self.assertGreater(ext["summary"]["arabic_homography_audit"]["dotless_rasm_collision_pct"], 0.0)

        # Verify parity between tokenpage_ple and standalone build_qwen4_clusters.py
        build_mod = _load_script_module("scripts/build_qwen4_clusters.py", "_test_build_qwen4_clusters")
        for tid, raw in enumerate(toks):
            self.assertEqual(classify_qwen4_token(tid, raw, None), build_mod.classify_token(tid, raw, None))

        cal_counts = {0: 10, 4: 8, 12: 7, 16: 5}
        cal_doms = {0: {"en", "code"}, 4: {"code"}, 12: {"ar"}, 16: {"cjk"}}
        p0 = build_l0_native(22)
        p1 = build_l1_zipf(22, cal_counts)
        p2 = build_l2_pure_cluster(22, ext["cp_clusters"], cal_counts)
        p2p = build_l2_plus_tiered(22, ext["cp_clusters"], ext["cluster_key_of"], cal_counts, cal_doms, bpe_head_per_codepage=2)
        p2b = build_l2_plus_bpe_tiered(22, ext["cp_clusters"], ext["cluster_key_of"], global_bpe_core=4, bpe_head_per_codepage=2)
        for p in (p0, p1, p2, p2p, p2b):
            verify_bijection(p, 22)
            self.assertGreaterEqual(count_pages_touched([0, 1, 12, 13], p, 512, 4096), 1)

        # Non-bijective permutation negative control
        with self.assertRaises(TokGroupError) as c_dup:
            verify_bijection([0, 0, 2, 3], 4)
        self.assertEqual(c_dup.exception.code, "PERM_DUP")

        # N-gram-major TokenPage directory locality win over prime-hashed Head-Major layout
        self.assertEqual(len(QWEN4_16_HEAD_PRIMES), 16)
        seq = [0, 1, 2, 3, 0, 1, 2, 3, 12, 13, 14, 15, 12, 13, 14, 15]
        ng_dir = build_ngram_major_tokenpage_directory([seq], ext["codepage_of"], ext["cluster_key_of"])
        loc = eval_ngram_page_locality(seq, ng_dir, head_row_bytes=34, page_bytes=4096)
        self.assertGreater(loc["covered_page_reduction_x"], 5.0)
        self.assertGreater(qwen4_ngram_hash((1, 2), 0, QWEN4_16_HEAD_PRIMES[0]), -1)

    def test_05_nullmodem_rle_budget_and_strict_json_controls(self) -> None:
        seq = [1, 1, 1, 1, 7, 7, 42, 42, 42, 0]
        blob = rle_encode_u16(seq)
        self.assertEqual(rle_decode_u16(blob), seq)

        # Malformed RLE negative control (zero run-length rejected)
        with self.assertRaises(TokGroupError) as c_rle:
            rle_decode_u16(struct.pack("<HH", 0, 5))
        self.assertEqual(c_rle.exception.code, "RLE_ZERO_RUN")

        acct = compute_nullmodem_residual_accounting(
            [i // 4 for i in range(64)], vocab_size=64, dim=128, num_centroids=16
        )
        self.assertGreater(acct["rle_compression_x"], 1.0)
        self.assertLess(acct["effective_bpw_rle_map"], acct["effective_bpw_raw_map"])

        budget = compute_b2_pro_ple_budget_exact()
        self.assertTrue(budget["gpu_addition_under_180mib"])
        self.assertTrue(budget["fits_8gib_64k"])
        self.assertAlmostEqual(budget["gpu_addition_mib"], 159.99, places=2)
        self.assertAlmostEqual(budget["vram_64k_free_mib"], 175.00, places=2)
        self.assertLess(budget["host_ram_tier20_gib"], 6.60)
        self.assertLess(budget["host_ram_tier15_gib"], 6.00)

        # Strict JSON negative controls
        with tempfile.TemporaryDirectory(prefix="tp_json_") as td:
            for label, payload, exp_code in (
                ("dup.json", b'{"a":1,"a":2}', "JSON_DUP_KEY"),
                ("nan.json", b'{"a":NaN}', "JSON_CONSTANT"),
                ("neg0.json", b'{"a":-0.0}', "JSON_NEG_ZERO"),
                ("crlf.json", b'{"a":1}\r\n', "JSON_CRLF"),
            ):
                fp = Path(td) / label
                fp.write_bytes(payload)
                with self.assertRaises(TokGroupError) as ctx:
                    load_json_strict(fp)
                self.assertEqual(ctx.exception.code, exp_code)

    def test_06_gl_whitening_and_regime_a_vs_regime_b_centroid_gate(self) -> None:
        import numpy as np

        rng = np.random.default_rng(20261205)
        v_n, n_heads, d_h, n_clusters = 256, 4, 16, 16
        cids = np.arange(v_n) % n_clusters
        cal_probs = np.ones(v_n, dtype=np.float64) / float(v_n)

        # Regime A: Strongly clustered embeddings + anisotropic gauge
        cents = rng.standard_normal((n_clusters, n_heads, d_h)) * 2.5
        e_reg_a = cents[cids] + rng.standard_normal((v_n, n_heads, d_h)) * 0.25
        wk = rng.standard_normal((64, n_heads * d_h)) * 0.3
        wv = rng.standard_normal((32, n_heads * d_h)) * 0.3

        gl_res = apply_gl_whitening_heads(e_reg_a, wk, wv, cal_probs)
        self.assertLess(gl_res["max_delta_f0"], 1e-12)
        wk_q, rt_m = quantize_mxfp8_proj(gl_res["W_key_folded"])
        self.assertEqual(rt_m, 0.0)
        self.assertEqual(wk_q.shape, wk.shape)

        enc_a = encode_decode_centroid_residual_block(gl_res["E_whitened"], cids, n_clusters, residual_kind="64pt")
        self.assertTrue(enc_a["gate"]["enable_centroids"])
        self.assertGreater(enc_a["r2_stats"]["r2_adj"], 0.50)
        self.assertEqual(enc_a["max_rt_err"], 0.0)
        self.assertGreater(enc_a["sqnr_db"], 10.0)

        # Regime B: Adversarial unclustered isotropic embeddings -> auto-gate MUST disable centroids
        e_reg_b = rng.standard_normal((v_n, n_heads, d_h))
        enc_b = encode_decode_centroid_residual_block(e_reg_b, cids, n_clusters, residual_kind="64pt")
        self.assertFalse(enc_b["gate"]["enable_centroids"])
        self.assertEqual(enc_b["gate"]["ple_mode"], PLE_MODE_FULLRANK_GL_ZIPF)
        self.assertEqual(enc_b["max_rt_err"], 0.0)

        # Direct D4 shifted 256-ball quantization parity
        rec, codes, scales, rt_err = quantize_d4_codebook_opt(e_reg_b, kind="shift256", group_size=64)
        self.assertEqual(rt_err, 0.0)
        self.assertEqual(rec.shape, e_reg_b.shape)
        self.assertGreater(len(codes), 0)
        self.assertGreater(len(scales), 0)

        # Selective threshold boundary check
        self.assertTrue(decide_centroid_gate(0.35)["enable_centroids"])
        self.assertTrue(decide_centroid_gate(0.24)["selective_per_codepage"])
        self.assertFalse(decide_centroid_gate(0.05)["enable_centroids"])

        stats_b = compute_cluster_r2_adj(e_reg_b, cids, n_clusters)
        self.assertLess(stats_b["r2_adj"], 0.19)

    def test_07_standalone_scripts_selftests_bit_exact(self) -> None:
        build_mod = _load_script_module("scripts/build_qwen4_clusters.py", "_test_build_qwen4_clusters_2")
        b1 = build_mod.run_self_test()
        b2 = build_mod.run_self_test()
        self.assertTrue(b1["overall_pass"])
        self.assertEqual(json.dumps(b1, sort_keys=True), json.dumps(b2, sort_keys=True))

        diag_mod = _load_script_module("scripts/diagnose_real_qwen4_ple.py", "_test_diag_qwen4_ple")
        d1 = diag_mod.run_mock_selftest()
        d2 = diag_mod.run_mock_selftest()
        self.assertTrue(d1["overall_pass"])
        self.assertEqual(json.dumps(d1, sort_keys=True), json.dumps(d2, sort_keys=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
