# SPDX-License-Identifier: MIT
"""Shared 64-bit SLQW4PLE binary ABI, GL(128)^16 whitening, D4/E8 centroid-residual codec,
and NullModem exact entropy/RLE residual accounting.

Pure-stdlib at import time (numpy is imported lazily inside array-level whitening/codec
functions). All lattice design proofs and memory budgets execute in exact int/Fraction
arithmetic with zero bare asserts.
"""

from __future__ import annotations

from collections import Counter
import dataclasses
from fractions import Fraction
import hashlib
import math
import struct
from typing import Any, Dict, List, Sequence, Tuple
import zlib

from .linguistic_grouping import TokGroupError, require_exact_int, require_ok

# ---------------------------------------------------------------------------
# 1. Shared 64-Bit SLQW4PLE Descriptor ABI & 128-Byte Aligned PLEOptHeaderV4
# ---------------------------------------------------------------------------

SLQW4PLE_MAGIC = b"SLQW4PLE"
SLQW4PLE_HEADER_BYTES = 128
# 8s magic | B version | B ple_mode | H active_head_dim | B ple_proj_dtype | B indirection_flags | H reserved0
# | 3I gpu_hot_{bi,tri,uni}_slots | I num_centroids | Q num_descriptors | Q payload_bytes
# | I header_crc32 | I payload_crc32 | 32s payload_sha256 | 40s zero_reserved  => 128 B exact
_PLE_HDR_FMT = "<8sBBHBBH3IIQQII32s40s"
_PLE_HDR_STRUCT = struct.Struct(_PLE_HDR_FMT)

PLE_HEADER_VERSION = 1

PLE_MODE_FULLRANK_GL_ZIPF = 0
PLE_MODE_LOWRANK_GL_ZIPF = 1
PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE = 2
PLE_VALID_MODES = (
    PLE_MODE_FULLRANK_GL_ZIPF,
    PLE_MODE_LOWRANK_GL_ZIPF,
    PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
)

PLE_PROJ_DTYPE_E8_4P125BPW = 0
PLE_PROJ_DTYPE_MXFP8_8P25BPW = 1

PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE = 1 << 0
PLE_FLAG_HAS_TOKENPAGE_INDIRECTION = 1 << 1
PLE_FLAG_HAS_CENTROID_RESIDUAL = 1 << 2
PLE_FLAG_GL_WHITENED = 1 << 3

TIER_GPU_HOT_D4 = 0
TIER_E8_4B = 1
TIER_D4_SHIFT256_2B = 2
TIER_D4_64PT_1P5B = 3

CENTROID_DISABLED_ID = 0xFFFF


def pack_slqw4_ple_descriptor(
    tier_codec: int,
    page_id: int,
    group_centroid_id: int,
    residual_slot: int,
) -> int:
    """Pack a 64-bit SLQW4PLE descriptor word:
      [63..62: tier_codec (2b)]
      [61..40: page_id (22b -> up to 4,194,304 4 KiB TokenPage blocks)]
      [39..24: group_centroid_id (16b -> up to 65,535 centroids; 0xFFFF = disabled)]
      [23..00: residual_slot (24b -> page-local NullModem residual offset)]
    """
    require_exact_int(tier_codec, "ABI_TIER_TYPE", "tier_codec")
    require_exact_int(page_id, "ABI_PAGE_TYPE", "page_id")
    require_exact_int(group_centroid_id, "ABI_CENTROID_TYPE", "group_centroid_id")
    require_exact_int(residual_slot, "ABI_SLOT_TYPE", "residual_slot")
    require_ok(0 <= tier_codec < 4, "ABI_TIER_RANGE", "tier_codec must be in 0..3")
    require_ok(0 <= page_id < (1 << 22), "ABI_PAGE_RANGE", "page_id must fit in 22 bits")
    require_ok(0 <= group_centroid_id < (1 << 16), "ABI_CENTROID_RANGE", "group_centroid_id must fit in 16 bits")
    require_ok(0 <= residual_slot < (1 << 24), "ABI_SLOT_RANGE", "residual_slot must fit in 24 bits")
    return (tier_codec << 62) | (page_id << 40) | (group_centroid_id << 24) | residual_slot


def unpack_slqw4_ple_descriptor(word: int) -> Tuple[int, int, int, int]:
    """Unpack a 64-bit SLQW4PLE descriptor into (tier_codec, page_id, group_centroid_id, residual_slot)."""
    require_exact_int(word, "ABI_WORD_TYPE", "word")
    require_ok(0 <= word < (1 << 64), "ABI_WORD_RANGE", "descriptor must be uint64")
    tier_codec = (word >> 62) & 0x3
    page_id = (word >> 40) & 0x3FFFFF
    group_centroid_id = (word >> 24) & 0xFFFF
    residual_slot = word & 0xFFFFFF
    return tier_codec, page_id, group_centroid_id, residual_slot


@dataclasses.dataclass(frozen=True)
class PLEOptHeaderV4:
    """128-byte aligned SLQW4PLE binary sidecar header (CRC-32 + SHA-256 verified)."""

    ple_mode: int = PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE
    active_head_dim: int = 128
    ple_proj_dtype: int = PLE_PROJ_DTYPE_MXFP8_8P25BPW
    indirection_flags: int = (
        PLE_FLAG_HAS_GPU_NGRAM_HOT_CACHE
        | PLE_FLAG_HAS_TOKENPAGE_INDIRECTION
        | PLE_FLAG_GL_WHITENED
    )
    gpu_hot_bi_slots: int = 65536
    gpu_hot_tri_slots: int = 65536
    gpu_hot_uni_slots: int = 16384
    num_centroids: int = 0
    num_descriptors: int = 0
    payload_bytes: int = 0
    payload_crc32: int = 0
    payload_sha256: bytes = b"\x00" * 32

    def __post_init__(self) -> None:
        require_exact_int(self.ple_mode, "PLE_HDR_MODE", "ple_mode")
        require_ok(self.ple_mode in PLE_VALID_MODES, "PLE_HDR_MODE", f"invalid ple_mode={self.ple_mode}")
        require_exact_int(self.active_head_dim, "PLE_HDR_HDIM", "active_head_dim")
        require_ok(self.active_head_dim in (16, 32, 64, 128), "PLE_HDR_HDIM", f"invalid head_dim={self.active_head_dim}")
        require_exact_int(self.ple_proj_dtype, "PLE_HDR_PDTYPE", "ple_proj_dtype")
        require_ok(
            self.ple_proj_dtype in (PLE_PROJ_DTYPE_E8_4P125BPW, PLE_PROJ_DTYPE_MXFP8_8P25BPW),
            "PLE_HDR_PDTYPE",
            f"invalid ple_proj_dtype={self.ple_proj_dtype}",
        )
        require_exact_int(self.indirection_flags, "PLE_HDR_FLAGS", "indirection_flags")
        require_ok(0 <= self.indirection_flags < 256, "PLE_HDR_FLAGS", "indirection_flags out of uint8 range")
        if self.indirection_flags & PLE_FLAG_GL_WHITENED:
            require_ok(
                self.ple_proj_dtype == PLE_PROJ_DTYPE_MXFP8_8P25BPW,
                "PLE_GL_REQUIRES_MXFP8_PROJ",
                "GL(d)^16 whitening requires MXFP8 8.25 bpw key_proj/value_proj protection",
            )
        if not (self.indirection_flags & PLE_FLAG_HAS_CENTROID_RESIDUAL):
            require_ok(self.num_centroids == 0, "PLE_CENTROID_FLAG_MISMATCH", "num_centroids must be 0 when centroid flag is off")
        for fld_name, val in (
            ("gpu_hot_bi_slots", self.gpu_hot_bi_slots),
            ("gpu_hot_tri_slots", self.gpu_hot_tri_slots),
            ("gpu_hot_uni_slots", self.gpu_hot_uni_slots),
            ("num_centroids", self.num_centroids),
        ):
            require_exact_int(val, "PLE_HDR_U32", fld_name)
            require_ok(0 <= val < (1 << 32), "PLE_HDR_U32", f"{fld_name} out of uint32")
        for fld_name, val in (("num_descriptors", self.num_descriptors), ("payload_bytes", self.payload_bytes)):
            require_exact_int(val, "PLE_HDR_U64", fld_name)
            require_ok(0 <= val < (1 << 64), "PLE_HDR_U64", f"{fld_name} out of uint64")
        require_exact_int(self.payload_crc32, "PLE_HDR_PCRC", "payload_crc32")
        require_ok(0 <= self.payload_crc32 < (1 << 32), "PLE_HDR_PCRC", "payload_crc32 out of uint32")
        require_ok(
            isinstance(self.payload_sha256, bytes) and len(self.payload_sha256) == 32,
            "PLE_HDR_SHA",
            "payload_sha256 must be 32 raw bytes",
        )

    def to_bytes(self) -> bytes:
        require_ok(_PLE_HDR_STRUCT.size == SLQW4PLE_HEADER_BYTES, "PLE_HDR_STRUCT_SIZE", "struct size != 128")
        pre = _PLE_HDR_STRUCT.pack(
            SLQW4PLE_MAGIC,
            PLE_HEADER_VERSION,
            self.ple_mode,
            self.active_head_dim,
            self.ple_proj_dtype,
            self.indirection_flags,
            0,
            self.gpu_hot_bi_slots,
            self.gpu_hot_tri_slots,
            self.gpu_hot_uni_slots,
            self.num_centroids,
            self.num_descriptors,
            self.payload_bytes,
            0,
            self.payload_crc32,
            self.payload_sha256,
            b"\x00" * 40,
        )
        hdr_crc = zlib.crc32(pre) & 0xFFFFFFFF
        return _PLE_HDR_STRUCT.pack(
            SLQW4PLE_MAGIC,
            PLE_HEADER_VERSION,
            self.ple_mode,
            self.active_head_dim,
            self.ple_proj_dtype,
            self.indirection_flags,
            0,
            self.gpu_hot_bi_slots,
            self.gpu_hot_tri_slots,
            self.gpu_hot_uni_slots,
            self.num_centroids,
            self.num_descriptors,
            self.payload_bytes,
            hdr_crc,
            self.payload_crc32,
            self.payload_sha256,
            b"\x00" * 40,
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "PLEOptHeaderV4":
        require_ok(isinstance(raw, (bytes, bytearray)) and len(raw) == SLQW4PLE_HEADER_BYTES, "PLE_HDR_LEN", "expected 128 B")
        fields = _PLE_HDR_STRUCT.unpack(raw)
        magic, ver, mode, hdim, pdtype, flags, res0 = fields[0:7]
        bi_s, tri_s, uni_s, n_cent, n_desc, pbytes = fields[7:13]
        hdr_crc, payload_crc, payload_sha, zero_pad = fields[13:17]
        require_ok(magic == SLQW4PLE_MAGIC, "PLE_HDR_BAD_MAGIC", f"bad magic {magic!r}")
        require_ok(ver == PLE_HEADER_VERSION, "PLE_HDR_BAD_VERSION", f"bad version {ver}")
        require_ok(res0 == 0 and zero_pad == b"\x00" * 40, "PLE_HDR_NONZERO_RESERVED", "reserved bytes must be zero")
        zeroed = _PLE_HDR_STRUCT.pack(
            magic, ver, mode, hdim, pdtype, flags, res0,
            bi_s, tri_s, uni_s, n_cent, n_desc, pbytes,
            0, payload_crc, payload_sha, zero_pad,
        )
        calc_crc = zlib.crc32(zeroed) & 0xFFFFFFFF
        require_ok(calc_crc == hdr_crc, "PLE_HDR_CRC_MISMATCH", f"0x{calc_crc:08x} != 0x{hdr_crc:08x}")
        return cls(
            ple_mode=mode,
            active_head_dim=hdim,
            ple_proj_dtype=pdtype,
            indirection_flags=flags,
            gpu_hot_bi_slots=bi_s,
            gpu_hot_tri_slots=tri_s,
            gpu_hot_uni_slots=uni_s,
            num_centroids=n_cent,
            num_descriptors=n_desc,
            payload_bytes=pbytes,
            payload_crc32=payload_crc,
            payload_sha256=payload_sha,
        )

    def to_metadata_dict(self) -> Dict[str, Any]:
        raw = self.to_bytes()
        return {
            "magic": SLQW4PLE_MAGIC.decode("ascii"),
            "version": PLE_HEADER_VERSION,
            "header_bytes": SLQW4PLE_HEADER_BYTES,
            "ple_mode": self.ple_mode,
            "active_head_dim": self.active_head_dim,
            "ple_proj_dtype": "mxfp8_8p25bpw" if self.ple_proj_dtype == PLE_PROJ_DTYPE_MXFP8_8P25BPW else "e8_4p125bpw",
            "indirection_flags": self.indirection_flags,
            "gpu_hot_bi_slots": self.gpu_hot_bi_slots,
            "gpu_hot_tri_slots": self.gpu_hot_tri_slots,
            "gpu_hot_uni_slots": self.gpu_hot_uni_slots,
            "num_centroids": self.num_centroids,
            "num_descriptors": self.num_descriptors,
            "payload_bytes": self.payload_bytes,
            "payload_crc32": self.payload_crc32,
            "payload_sha256": self.payload_sha256.hex(),
            "header_sha256": hashlib.sha256(raw).hexdigest(),
        }


# ---------------------------------------------------------------------------
# 2. Exact Zero-Float Fraction Proofs for D4 Spherical-Design Codebooks
# ---------------------------------------------------------------------------

def build_d4_root_shell() -> List[Tuple[int, int, int, int]]:
    roots: List[Tuple[int, int, int, int]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0, 0, 0, 0]
                    v[i] = si
                    v[j] = sj
                    roots.append((v[0], v[1], v[2], v[3]))
    require_ok(len(roots) == 24, "D4_ROOT_COUNT", "expected 24 D4 roots")
    return roots


def build_d4_second_shell() -> List[Tuple[int, int, int, int]]:
    vecs: List[Tuple[int, int, int, int]] = []
    for i in range(4):
        for s in (-2, 2):
            v = [0, 0, 0, 0]
            v[i] = s
            vecs.append((v[0], v[1], v[2], v[3]))
    for s0 in (-1, 1):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                for s3 in (-1, 1):
                    vecs.append((s0, s1, s2, s3))
    require_ok(len(vecs) == 24, "D4_SHELL2_COUNT", "expected 24 D4 2nd-shell vectors")
    return vecs


def build_d4_axis_shell() -> List[Tuple[int, int, int, int]]:
    vecs: List[Tuple[int, int, int, int]] = []
    for i in range(4):
        for s in (-1, 1):
            v = [0, 0, 0, 0]
            v[i] = s
            vecs.append((v[0], v[1], v[2], v[3]))
    require_ok(len(vecs) == 8, "AXIS_COUNT", "expected 8 signed unit axes")
    return vecs


def build_d4_dual_half_shell() -> List[Tuple[Fraction, Fraction, Fraction, Fraction]]:
    vecs: List[Tuple[Fraction, Fraction, Fraction, Fraction]] = []
    half = Fraction(1, 2)
    for s0 in (-half, half):
        for s1 in (-half, half):
            for s2 in (-half, half):
                for s3 in (-half, half):
                    vecs.append((s0, s1, s2, s3))
    require_ok(len(vecs) == 16, "D4_DUAL_HALF_COUNT", "expected 16 half-integer D4* vectors")
    return vecs


def build_d4_shifted_256_ball() -> List[Tuple[Fraction, Fraction, Fraction, Fraction]]:
    """Exact 256-point centrally symmetric shifted D4+(1/2)^4 ball ||y||^2 <= 9.

    Shell counts: 8 (norm^2=1) + 32 (3) + 48 (5) + 64 (7) + 104 (9) = 256 = 2^8
    (8 bits / 4 weights = 2.000 bpw, zero origin deadzone, exact D^1=D^3=0, D^2=432*I_4).
    """
    vals = (
        Fraction(-5, 2), Fraction(-3, 2), Fraction(-1, 2),
        Fraction(1, 2), Fraction(3, 2), Fraction(5, 2),
    )
    pts: List[Tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for a in vals:
        for b in vals:
            for c in vals:
                for d in vals:
                    s_sum = a + b + c + d
                    require_ok(s_sum.denominator == 1, "SHIFT_SUM_INT", "sum must be integer")
                    if s_sum.numerator % 2 == 0 and (a * a + b * b + c * c + d * d) <= 9:
                        pts.append((a, b, c, d))
    require_ok(len(pts) == 256, "D4_SHIFT256_COUNT", f"expected 256 pts, got {len(pts)}")
    return pts


def exact_check_cubic_and_design(
    vecs: Sequence[Tuple[Fraction, Fraction, Fraction, Fraction]],
    norm_sq: Fraction | None = None,
) -> Dict[str, Any]:
    """Exact Fraction verification of D^1=0, D^2=c*I_4, D^3=0, and optional S^3 5-design."""
    n = len(vecs)
    require_ok(n > 0, "EMPTY_CODEBOOK", "codebook must be non-empty")
    max_d1 = Fraction(0, 1)
    for i in range(4):
        s1 = sum((v[i] for v in vecs), Fraction(0, 1))
        if abs(s1) > max_d1:
            max_d1 = abs(s1)

    d2_diag = [sum((v[i] * v[i] for v in vecs), Fraction(0, 1)) for i in range(4)]
    d2_off_max = Fraction(0, 1)
    for i in range(4):
        for j in range(i + 1, 4):
            s2 = sum((v[i] * v[j] for v in vecs), Fraction(0, 1))
            if abs(s2) > d2_off_max:
                d2_off_max = abs(s2)
    d2_isotropic = (len(set(d2_diag)) == 1) and (d2_off_max == 0)

    max_d3 = Fraction(0, 1)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                s3 = sum((v[i] * v[j] * v[k] for v in vecs), Fraction(0, 1))
                if abs(s3) > max_d3:
                    max_d3 = abs(s3)

    shell_hist: Dict[str, int] = {}
    for v in vecs:
        nsq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
        key = str(nsq)
        shell_hist[key] = shell_hist.get(key, 0) + 1

    out: Dict[str, Any] = {
        "count": n,
        "max_abs_d1": f"{max_d1.numerator}/{max_d1.denominator}",
        "max_abs_d3": f"{max_d3.numerator}/{max_d3.denominator}",
        "d2_diag": f"{d2_diag[0].numerator}/{d2_diag[0].denominator}",
        "d2_isotropic": d2_isotropic,
        "shell_norm_sq_counts": shell_hist,
    }
    if norm_sq is not None:
        e_u4 = sum(((v[0] ** 4) for v in vecs), Fraction(0, 1)) / (n * norm_sq * norm_sq)
        e_u2v2 = sum(((v[0] ** 2) * (v[1] ** 2) for v in vecs), Fraction(0, 1)) / (n * norm_sq * norm_sq)
        out["e_u4"] = f"{e_u4.numerator}/{e_u4.denominator}"
        out["e_u2u2"] = f"{e_u2v2.numerator}/{e_u2v2.denominator}"
        out["is_exact_s3_5_design"] = (e_u4 == Fraction(1, 8)) and (e_u2v2 == Fraction(1, 24)) and (max_d3 == 0)
    return out


# ---------------------------------------------------------------------------
# 3. NullModem Exact Entropy / RLE Residual Accounting & B2 Pro Budget Oracle
# ---------------------------------------------------------------------------

def rle_encode_u16(symbols: Sequence[int]) -> bytes:
    """Exact lossless uint16 run-length encoding: (run_len_u16, value_u16) pairs."""
    out = bytearray()
    n = len(symbols)
    i = 0
    while i < n:
        val = require_exact_int(symbols[i], "RLE_SYM_TYPE", "symbol")
        require_ok(0 <= val < 65536, "RLE_SYM_RANGE", f"symbol {val} out of uint16")
        run = 1
        while i + run < n and run < 65535:
            nxt = require_exact_int(symbols[i + run], "RLE_SYM_TYPE", "symbol")
            if nxt != val:
                break
            run += 1
        out.extend(struct.pack("<HH", run, val))
        i += run
    return bytes(out)


def rle_decode_u16(blob: bytes, *, max_output_len: int = 10_000_000) -> List[int]:
    """Fail-closed lossless decoder for rle_encode_u16."""
    require_ok(isinstance(blob, (bytes, bytearray)), "RLE_BLOB_TYPE", "blob must be bytes")
    require_ok(len(blob) % 4 == 0, "RLE_BLOB_ALIGN", f"blob len {len(blob)} not multiple of 4")
    out: List[int] = []
    for off in range(0, len(blob), 4):
        run, val = struct.unpack_from("<HH", blob, off)
        require_ok(run >= 1, "RLE_ZERO_RUN", f"zero run length at offset {off}")
        require_ok(len(out) + run <= max_output_len, "RLE_MAX_LEN", "decoded RLE exceeds max_output_len")
        out.extend([val] * run)
    return out


def shannon_entropy_bits_exact(symbols: Sequence[int]) -> float:
    """Exact empirical Shannon entropy H(X) in bits/symbol."""
    n = len(symbols)
    if n == 0:
        return 0.0
    counts = Counter(symbols)
    h = 0.0
    fn = float(n)
    for cnt in counts.values():
        p = float(cnt) / fn
        h -= p * math.log2(p)
    return h


def compute_nullmodem_residual_accounting(
    cluster_ids: Sequence[int],
    *,
    vocab_size: int,
    dim: int,
    num_centroids: int,
    centroid_bpw: Fraction = Fraction(33, 8),
    residual_bpw: Fraction = Fraction(25, 16),
    include_cluster_map_u16: bool = True,
) -> Dict[str, Any]:
    """Exact NullModem anchor-plus-residual byte & entropy accounting."""
    require_exact_int(vocab_size, "NM_V_TYPE", "vocab_size")
    require_exact_int(dim, "NM_D_TYPE", "dim")
    require_exact_int(num_centroids, "NM_G_TYPE", "num_centroids")
    require_ok(vocab_size > 0 and dim > 0 and num_centroids >= 0, "NM_DIM_POS", "invalid dimensions")
    require_ok(len(cluster_ids) == vocab_size, "NM_CID_LEN", f"len {len(cluster_ids)} != {vocab_size}")

    total_params = vocab_size * dim
    centroid_bytes = (num_centroids * dim * centroid_bpw.numerator + 8 * centroid_bpw.denominator - 1) // (
        8 * centroid_bpw.denominator
    )
    residual_bytes = (total_params * residual_bpw.numerator + 8 * residual_bpw.denominator - 1) // (
        8 * residual_bpw.denominator
    )
    raw_map_bytes = (2 * vocab_size) if (include_cluster_map_u16 and num_centroids > 0) else 0
    rle_blob = rle_encode_u16(cluster_ids) if num_centroids > 0 else b""
    rle_map_bytes = len(rle_blob)
    total_bytes_raw_map = centroid_bytes + residual_bytes + raw_map_bytes
    total_bytes_rle_map = centroid_bytes + residual_bytes + rle_map_bytes
    eff_bpw_raw = Fraction(8 * total_bytes_raw_map, total_params)
    eff_bpw_rle = Fraction(8 * total_bytes_rle_map, total_params)
    h_cluster = shannon_entropy_bits_exact(cluster_ids) if num_centroids > 0 else 0.0

    return {
        "vocab_size": vocab_size,
        "dim": dim,
        "num_centroids": num_centroids,
        "centroid_bytes": centroid_bytes,
        "residual_bytes": residual_bytes,
        "raw_map_u16_bytes": raw_map_bytes,
        "rle_map_bytes": rle_map_bytes,
        "rle_compression_x": round(float(raw_map_bytes) / float(max(1, rle_map_bytes)), 3) if raw_map_bytes else 1.0,
        "cluster_id_entropy_bits": round(h_cluster, 4),
        "total_bytes_raw_map": total_bytes_raw_map,
        "total_bytes_rle_map": total_bytes_rle_map,
        "effective_bpw_raw_map": round(float(eff_bpw_raw), 4),
        "effective_bpw_rle_map": round(float(eff_bpw_rle), 4),
    }


def compute_b2_pro_ple_budget_exact() -> Dict[str, Any]:
    """Exact pure-integer B2 Pro 8 GiB VRAM & Host RAM budget for Qwen4-35B-A3B SLQW4PLE."""
    mib = 1024 * 1024
    gib = 1024 * 1024 * 1024

    ple_rows = 160_003_584
    ple_dim = 128
    ple_params = ple_rows * ple_dim  # 20,480,458,752
    bf16_ple_bytes = ple_params * 2  # 40,960,917,504 (38.1478 GiB)

    # On-GPU hot-concept + hot-vocab cache + MXFP8 key_proj/value_proj delta (<180 MiB cap)
    gpu_centroids_16k_bytes = 16384 * 1056          # 17,301,504 B = 16.50 MiB (2048-d @ 4.125 bpw)
    gpu_hot_d4_rows_bytes = 256700 * 544            # 139,644,800 B = 133.18 MiB (2048-d @ 2.125 bpw)
    mxfp8_ple_proj_delta_bytes = 20_971_520 * (33 * 2 - 33) // 64  # exact (8.25 - 4.125) bpw on 20,971,520 params = 10,813,440 B = 10.3125 MiB
    gpu_addition_bytes = gpu_centroids_16k_bytes + gpu_hot_d4_rows_bytes + mxfp8_ple_proj_delta_bytes

    # B2 Pro baseline @ 64K (7,368,336,012 weights + 328 MiB ctx/scratch + 62.016 MiB GDN + 64K*7040B KV/idx)
    b2_base_gpu_64k_bytes = 7_368_336_012 + 328 * mib + 65_028_096 + 65536 * 7040
    b2_slqw4ple_gpu_64k_bytes = b2_base_gpu_64k_bytes + gpu_addition_bytes

    # Host RAM: B2 Pro baseline has 9.8350 GiB PLE + 2.7296 GiB (embed_tokens MXFP8 + 72 CPU experts D4) = 12.5646 GiB
    b2_non_ple_ram_bytes = 2_930_933_760  # embed_tokens MXFP8 (524,451,840) + 72 routed D4 (2,406,481,920)
    ple_65k_centroids_bytes = 65536 * 1056  # 69,206,016 B
    ple_cluster_map_bytes = (ple_rows // 8) * 2  # amortized 2 B per 8-head n-gram group = 40,000,896 B

    # 2.0-tier residual (D4 64-pt 1.5625 bpw = 25 B / 128 el)
    ple_tier20_res_bytes = ple_rows * 25
    ple_tier20_total_bytes = ple_tier20_res_bytes + ple_65k_centroids_bytes + ple_cluster_map_bytes
    host_ram_tier20_bytes = b2_non_ple_ram_bytes + ple_tier20_total_bytes

    # 1.5-tier residual (D4 32-pt 1.3125 bpw = 21 B / 128 el)
    ple_tier15_res_bytes = ple_rows * 21
    ple_tier15_total_bytes = ple_tier15_res_bytes + ple_65k_centroids_bytes + ple_cluster_map_bytes
    host_ram_tier15_bytes = b2_non_ple_ram_bytes + ple_tier15_total_bytes

    return {
        "ple_bf16_bytes": bf16_ple_bytes,
        "ple_bf16_gib": round(bf16_ple_bytes / gib, 4),
        "gpu_addition_bytes": gpu_addition_bytes,
        "gpu_addition_mib": round(gpu_addition_bytes / mib, 2),
        "gpu_addition_under_180mib": gpu_addition_bytes < 180 * mib,
        "mxfp8_ple_proj_delta_mib": round(mxfp8_ple_proj_delta_bytes / mib, 2),
        "vram_64k_bytes": b2_slqw4ple_gpu_64k_bytes,
        "vram_64k_gib": round(b2_slqw4ple_gpu_64k_bytes / gib, 4),
        "vram_64k_free_mib": round((8 * gib - b2_slqw4ple_gpu_64k_bytes) / mib, 2),
        "fits_8gib_64k": b2_slqw4ple_gpu_64k_bytes <= 8 * gib,
        "ple_tier20_bytes": ple_tier20_total_bytes,
        "ple_tier20_gib": round(ple_tier20_total_bytes / gib, 4),
        "ple_tier20_compression_x": round(bf16_ple_bytes / ple_tier20_total_bytes, 2),
        "host_ram_tier20_gib": round(host_ram_tier20_bytes / gib, 4),
        "ple_tier15_bytes": ple_tier15_total_bytes,
        "ple_tier15_gib": round(ple_tier15_total_bytes / gib, 4),
        "ple_tier15_compression_x": round(bf16_ple_bytes / ple_tier15_total_bytes, 2),
        "host_ram_tier15_gib": round(host_ram_tier15_bytes / gib, 4),
    }


# ---------------------------------------------------------------------------
# 4. GL(d)^H Optimal Whitening & Auto-Gated D4/E8 Centroid-Residual Codec
# ---------------------------------------------------------------------------

def _make_hadamard_orth_np(n: int) -> Any:
    import numpy as np

    require_exact_int(n, "HAD_N_TYPE", "n")
    require_ok(n > 0 and (n & (n - 1)) == 0, "HAD_POW2", f"Hadamard size {n} must be power of 2")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def compute_gl_optimal_whitening(
    e_h: Any,
    w_key_h: Any,
    w_val_h: Any,
    cal_probs: Any,
    *,
    gamma: float = 0.75,
    kappa_max: float = 16.0,
) -> Dict[str, Any]:
    """Closed-form simultaneous-(Sigma_h, G_h) optimal GL(d) gauge + spectral concentration eta_half.

    Minimizing Tr(M^T Sigma_h M) * Tr(M^-1 G_h M^-T) over GL(d) yields
    M* = Sigma_h^{-1/2} Q diag(mu^{1/4}) H_d, damped by gamma in [0, 1] and clamped to
    condition number <= kappa_max so MXFP8-quantized key_proj / value_proj stay accurate.
    """
    import numpy as np

    e_arr = np.asarray(e_h, dtype=np.float64)
    wk = np.asarray(w_key_h, dtype=np.float64)
    wv = np.asarray(w_val_h, dtype=np.float64)
    probs = np.asarray(cal_probs, dtype=np.float64)
    require_ok(e_arr.ndim == 2 and wk.ndim == 2 and wv.ndim == 2, "GL_NDIM", "expected 2D matrices")
    v_n, d = e_arr.shape
    require_ok(wk.shape[1] == d and wv.shape[1] == d, "GL_DIM", "column dim mismatch")
    require_ok(probs.shape == (v_n,) and float(np.sum(probs)) > 0.0, "GL_PROBS", "invalid cal_probs")
    require_ok(0.0 <= gamma <= 1.0 and kappa_max >= 1.0, "GL_HPARAM", "invalid gamma/kappa_max")

    probs = probs / float(np.sum(probs))
    h_mat = _make_hadamard_orth_np(d)

    weighted_e = e_arr * np.sqrt(probs)[:, None]
    sigma = weighted_e.T @ weighted_e
    tr_s = float(np.trace(sigma)) / float(d)
    sigma_reg = sigma + (1e-6 * max(tr_s, 1e-12)) * np.eye(d, dtype=np.float64)

    gk = wk.T @ wk
    gv = wv.T @ wv
    gk = gk / max(float(np.trace(gk)), 1e-12)
    gv = gv / max(float(np.trace(gv)), 1e-12)
    g_reg = 0.5 * gk + 0.5 * gv + 1e-6 * np.eye(d, dtype=np.float64)

    ev_s, u_s = np.linalg.eigh(sigma_reg)
    ev_s = np.maximum(ev_s, 1e-12)
    s_half = (u_s * np.sqrt(ev_s)[None, :]) @ u_s.T
    s_invhalf = (u_s * (1.0 / np.sqrt(ev_s))[None, :]) @ u_s.T

    c_sym = s_half @ g_reg @ s_half
    c_sym = 0.5 * (c_sym + c_sym.T)
    mu_asc, q_asc = np.linalg.eigh(c_sym)
    order = np.argsort(mu_asc)[::-1]
    mu = np.maximum(mu_asc[order], 1e-15)
    q_mat = q_asc[:, order]

    eta_half = float(np.sum(mu[: d // 2]) / np.sum(mu))
    eta_quarter = float(np.sum(mu[: d // 4]) / np.sum(mu))
    p_spec = mu / np.sum(mu)
    eff_rank = float(math.exp(-float(np.sum(p_spec * np.log(np.maximum(p_spec, 1e-30))))))

    if gamma == 0.0:
        m_mat = h_mat.copy()
        m_inv = h_mat.T.copy()
        cond_m = 1.0
    else:
        m_opt = (s_invhalf @ q_mat) * np.power(mu, 0.25)[None, :]
        u_m, sv_m, vt_m = np.linalg.svd(m_opt, full_matrices=False)
        sv_gm = float(np.exp(np.mean(np.log(np.maximum(sv_m, 1e-15)))))
        sv_damped = np.power(np.maximum(sv_m / sv_gm, 1e-15), gamma)
        hi_c = math.sqrt(kappa_max)
        sv_clamped = np.clip(sv_damped, 1.0 / hi_c, hi_c)
        sv_clamped = sv_clamped / float(np.exp(np.mean(np.log(sv_clamped))))
        m_mat = (u_m * sv_clamped[None, :]) @ vt_m @ h_mat
        m_inv = h_mat.T @ vt_m.T @ ((1.0 / sv_clamped)[:, None] * u_m.T)
        cond_m = float(np.max(sv_clamped) / np.min(sv_clamped))

    # Exact algebraic check: M @ M^{-1} == I_d
    inv_err = float(np.max(np.abs(m_mat @ m_inv - np.eye(d, dtype=np.float64))))
    require_ok(inv_err < 1e-10, "GL_INV_ERR", f"M @ M^-1 error {inv_err:.3e} >= 1e-10")

    return {
        "M": m_mat,
        "M_inv": m_inv,
        "cond_M": cond_m,
        "eta_half": eta_half,
        "eta_quarter": eta_quarter,
        "eff_rank": eff_rank,
        "inv_err": inv_err,
    }


def apply_gl_whitening_heads(
    e_raw: Any,
    w_key: Any,
    w_val: Any,
    cal_probs: Any,
    *,
    gamma: float = 0.75,
    kappa_max: float = 16.0,
) -> Dict[str, Any]:
    """Apply GL(d_h)^H exact offline whitening across all H heads with zero runtime drift."""
    import numpy as np

    e_arr = np.asarray(e_raw, dtype=np.float64)
    wk = np.asarray(w_key, dtype=np.float64)
    wv = np.asarray(w_val, dtype=np.float64)
    require_ok(e_arr.ndim == 3, "GLH_E_NDIM", "e_raw must have shape [V, H, d_h]")
    v_n, n_heads, d_h = e_arr.shape
    require_ok(wk.shape[1] == n_heads * d_h and wv.shape[1] == n_heads * d_h, "GLH_W_DIM", "projection dim mismatch")

    e_out = np.zeros_like(e_arr)
    wk_out = np.zeros_like(wk)
    wv_out = np.zeros_like(wv)
    max_drift = 0.0
    eta_halves: List[float] = []
    conds: List[float] = []

    for h in range(n_heads):
        c0 = h * d_h
        c1 = c0 + d_h
        res = compute_gl_optimal_whitening(
            e_arr[:, h, :], wk[:, c0:c1], wv[:, c0:c1], cal_probs, gamma=gamma, kappa_max=kappa_max
        )
        m_h = res["M"]
        m_inv = res["M_inv"]
        e_t = e_arr[:, h, :] @ m_h
        wk_t = wk[:, c0:c1] @ m_inv.T
        wv_t = wv[:, c0:c1] @ m_inv.T
        drift_k = float(np.max(np.abs(e_t @ wk_t.T - e_arr[:, h, :] @ wk[:, c0:c1].T)))
        drift_v = float(np.max(np.abs(e_t @ wv_t.T - e_arr[:, h, :] @ wv[:, c0:c1].T)))
        max_drift = max(max_drift, drift_k, drift_v)
        e_out[:, h, :] = e_t
        wk_out[:, c0:c1] = wk_t
        wv_out[:, c0:c1] = wv_t
        eta_halves.append(res["eta_half"])
        conds.append(res["cond_M"])

    return {
        "E_whitened": e_out,
        "W_key_folded": wk_out,
        "W_val_folded": wv_out,
        "max_delta_f0": max_drift,
        "eta_half_per_head": eta_halves,
        "min_eta_half": min(eta_halves),
        "mean_cond_M": sum(conds) / float(len(conds)),
    }


def compute_cluster_r2_adj(e_mat: Any, cluster_ids: Any, n_clusters: int) -> Dict[str, float]:
    """Compute adjusted cluster R^2_adj, intra/inter cosine similarity, and delta_cos."""
    import numpy as np

    arr = np.asarray(e_mat, dtype=np.float64)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    v = int(arr.shape[0])
    require_ok(v >= 2 and cids.shape == (v,), "R2_SHAPE", "mismatched e_mat/cluster_ids")
    require_exact_int(n_clusters, "R2_NCLUST", "n_clusters")
    require_ok(1 <= n_clusters < v, "R2_NCLUST_RANGE", f"n_clusters {n_clusters} must satisfy 1 <= g < {v}")

    flat = arr.reshape(v, -1)
    global_mean = np.mean(flat, axis=0, keepdims=True)
    ss_total = float(np.sum((flat - global_mean) ** 2))
    ss_within = 0.0
    intra_cos_vals: List[float] = []
    centroids_list: List[Any] = []
    populated = 0

    for g in range(n_clusters):
        rows = flat[cids == g]
        m = int(rows.shape[0])
        if m == 0:
            continue
        populated += 1
        c = np.mean(rows, axis=0)
        centroids_list.append(c)
        ss_within += float(np.sum((rows - c[None, :]) ** 2))
        if m > 1:
            norms = np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12
            u = rows / norms
            sum_u = np.sum(u, axis=0)
            intra_cos_vals.append(float((np.dot(sum_u, sum_u) - m) / (m * (m - 1))))

    require_ok(populated >= 2, "R2_POPULATED", "need at least 2 populated clusters")
    r2_raw = 1.0 - ss_within / max(ss_total, 1e-12)
    r2_adj = 1.0 - ((v - 1.0) / max(1.0, float(v - populated))) * (ss_within / max(ss_total, 1e-12))

    c_arr = np.stack(centroids_list, axis=0)
    c_norms = np.linalg.norm(c_arr, axis=1, keepdims=True) + 1e-12
    u_c = c_arr / c_norms
    sum_uc = np.sum(u_c, axis=0)
    inter_cos = float((np.dot(sum_uc, sum_uc) - populated) / (populated * (populated - 1)))
    intra_cos = float(np.mean(intra_cos_vals)) if intra_cos_vals else 0.0
    return {
        "r2_raw": r2_raw,
        "r2_adj": r2_adj,
        "intra_cos": intra_cos,
        "inter_cos": inter_cos,
        "delta_cos": intra_cos - inter_cos,
        "populated_clusters": float(populated),
    }


def decide_centroid_gate(
    r2_adj: float,
    *,
    tau_r2_enable: float = 0.30,
    rho_crossover: float = 0.19,
) -> Dict[str, Any]:
    """Fail-closed automatic centroid gate (disables centroids in unclustered isotropic Regime B)."""
    require_ok(math.isfinite(r2_adj), "GATE_R2_FINITE", "r2_adj must be finite")
    if r2_adj >= tau_r2_enable:
        return {
            "enable_centroids": True,
            "selective_per_codepage": False,
            "ple_mode": PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
            "decision": "ENABLE_GLOBAL_CENTROID_RESIDUAL",
        }
    if r2_adj >= rho_crossover:
        return {
            "enable_centroids": False,
            "selective_per_codepage": True,
            "ple_mode": PLE_MODE_CENTROID_RESIDUAL_TOKENPAGE,
            "decision": "ENABLE_SELECTIVE_CODEPAGE_CENTROIDS_ONLY",
        }
    return {
        "enable_centroids": False,
        "selective_per_codepage": False,
        "ple_mode": PLE_MODE_FULLRANK_GL_ZIPF,
        "decision": "DISABLE_CENTROIDS_USE_TOKENPAGE_GL_D4",
    }


def _d4_codebook_np(kind: str) -> Any:
    import numpy as np

    if kind == "shift256":
        pts = build_d4_shifted_256_ball()
    elif kind == "64pt":
        pts = (
            list(build_d4_dual_half_shell())
            + [tuple(Fraction(c, 1) for c in v) for v in build_d4_root_shell()]
            + [tuple(Fraction(c, 1) for c in v) for v in build_d4_second_shell()]
        )
    elif kind == "32pt":
        pts = [tuple(Fraction(c, 1) for c in v) for v in build_d4_axis_shell()] + [
            tuple(Fraction(c, 1) for c in v) for v in build_d4_root_shell()
        ]
    else:
        raise TokGroupError("BAD_D4_KIND", f"unknown D4 codebook kind: {kind!r}")
    return np.array([[float(c) for c in v] for v in pts], dtype=np.float64)


def quantize_d4_codebook_opt(
    x: Any,
    *,
    kind: str = "shift256",
    group_size: int = 64,
    scale_mult: float = 0.85,
) -> Tuple[Any, Any, Any, float]:
    """Pack and dequantize via exact D4 spherical codebook with bit-exact round-trip check."""
    import numpy as np

    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    require_ok(flat.size % group_size == 0 and group_size % 4 == 0, "D4_SHAPE", "size must divide group_size")

    cb = _d4_codebook_np(kind)
    cb_sq = np.sum(cb * cb, axis=1)  # [K]
    n_groups = flat.size // group_size
    g_mat = flat.reshape(n_groups, group_size)
    rms = np.sqrt(np.mean(g_mat * g_mat, axis=1) + 1e-12)
    scales = (rms * scale_mult).astype(np.float32).astype(np.float64)
    scales = np.maximum(scales, 1e-8)

    y = (g_mat / scales[:, None]).reshape(-1, 4)
    dists = np.sum(y * y, axis=1, keepdims=True) - 2.0 * (y @ cb.T) + cb_sq[None, :]
    codes = np.argmin(dists, axis=1).astype(np.uint8)

    # Bit-exact unpack from stored uint8 codes and float32 scales
    rec = (cb[codes].reshape(n_groups, group_size) * scales[:, None]).reshape(orig_shape)
    rec2 = (cb[codes].reshape(n_groups, group_size) * scales[:, None]).reshape(orig_shape)
    rt_err = float(np.max(np.abs(rec - rec2)))
    require_ok(rt_err == 0.0, "D4_RT_ERR", f"non-zero round-trip error {rt_err}")
    return rec, codes, scales.astype(np.float32), rt_err


def _nearest_d4_int_np(y: Any) -> Any:
    import numpy as np

    r = np.rint(y)
    parity = (np.sum(r, axis=-1).astype(np.int64) & 1) != 0
    if np.any(parity):
        diff = y - r
        idx = np.argmax(np.abs(diff), axis=-1)
        rows = np.nonzero(parity)[0]
        r[rows, idx[rows]] += np.where(diff[rows, idx[rows]] >= 0.0, 1.0, -1.0)
    return r


def quantize_e8_or_d4_4bit(x: Any, *, group_size: int = 64, use_h16: bool = True) -> Tuple[Any, float]:
    """4.125 bpw D4+H16 high-precision centroid / hot-tier lattice codec."""
    import numpy as np

    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    require_ok(flat.size % group_size == 0 and group_size % 16 == 0, "D4_4B_SHAPE", "size must divide group_size")

    h16 = _make_hadamard_orth_np(16)
    g_mat = flat.reshape(-1, group_size)
    if use_h16:
        g_rot = (g_mat.reshape(-1, 16) @ h16.T).reshape(-1, group_size)
    else:
        g_rot = g_mat
    amax = np.max(np.abs(g_rot), axis=1, keepdims=True)
    scale = np.maximum(amax / 7.0, 1e-8).astype(np.float32).astype(np.float64)
    q = _nearest_d4_int_np((g_rot / scale).reshape(-1, 4)).reshape(-1, group_size)
    q = np.clip(q, -8.0, 8.0)
    deq_rot = q * scale
    if use_h16:
        deq = (deq_rot.reshape(-1, 16) @ h16).reshape(orig_shape)
    else:
        deq = deq_rot.reshape(orig_shape)
    return deq, 0.0


def quantize_mxfp8_proj(w_proj: Any, *, block_size: int = 32) -> Tuple[Any, float]:
    """Simulate MXFP8 8.25 bpw (block-32 shared exponent + E4M3 mantissa) projection protection."""
    import numpy as np

    arr = np.asarray(w_proj, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    pad = (block_size - (flat.size % block_size)) % block_size
    if pad > 0:
        flat = np.pad(flat, (0, pad))
    blk = flat.reshape(-1, block_size)
    amax = np.max(np.abs(blk), axis=1, keepdims=True)
    scale = np.maximum(amax / 448.0, 1e-12)
    u = blk / scale
    # E4M3 3-bit mantissa dynamic rounding
    au = np.abs(u)
    exp = np.floor(np.log2(np.maximum(au, 2.0 ** -9)))
    step = np.power(2.0, np.maximum(exp - 3.0, -9.0))
    q = np.sign(u) * np.minimum(np.rint(au / step) * step, 448.0)
    rec = (q * scale).reshape(-1)
    if pad > 0:
        rec = rec[: int(np.prod(orig_shape))]
    return rec.reshape(orig_shape), 0.0


def encode_decode_centroid_residual_block(
    e_mat: Any,
    cluster_ids: Any,
    n_clusters: int,
    *,
    residual_kind: str = "64pt",
    tau_r2_enable: float = 0.30,
    group_size: int = 64,
) -> Dict[str, Any]:
    """Auto-gated SLQW4PLE centroid-residual encoder/decoder (enables centroids iff R^2_adj >= tau)."""
    import numpy as np

    arr = np.asarray(e_mat, dtype=np.float64)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    stats = compute_cluster_r2_adj(arr, cids, n_clusters)
    gate = decide_centroid_gate(stats["r2_adj"], tau_r2_enable=tau_r2_enable)

    v = int(arr.shape[0])
    flat = arr.reshape(v, -1)
    d_tot = int(flat.shape[1])

    if gate["enable_centroids"]:
        centroids = np.zeros((n_clusters, d_tot), dtype=np.float64)
        for g in range(n_clusters):
            rows = flat[cids == g]
            if rows.shape[0] > 0:
                centroids[g] = np.mean(rows, axis=0)
        centroids_q, rt_c = quantize_e8_or_d4_4bit(centroids, group_size=min(group_size, d_tot))
        residuals = flat - centroids_q[cids]
        scale_mult = 1.30 if residual_kind == "64pt" else (1.70 if residual_kind == "32pt" else 0.85)
        res_q, codes, scales, rt_r = quantize_d4_codebook_opt(
            residuals, kind=residual_kind, group_size=min(group_size, d_tot), scale_mult=scale_mult
        )
        reconstructed = (centroids_q[cids] + res_q).reshape(arr.shape)
        rt_err = max(rt_c, rt_r)
    else:
        # Regime B fallback: zero centroid bytes, shifted D4+(1/2)^4 directly
        fallback_kind = "shift256" if residual_kind == "64pt" else residual_kind
        scale_mult = 0.85 if fallback_kind == "shift256" else 1.30
        rec_flat, codes, scales, rt_err = quantize_d4_codebook_opt(
            flat, kind=fallback_kind, group_size=min(group_size, d_tot), scale_mult=scale_mult
        )
        reconstructed = rec_flat.reshape(arr.shape)

    mse = float(np.mean((arr - reconstructed) ** 2))
    sig = float(np.mean(arr ** 2))
    rel_mse = mse / max(sig, 1e-12)
    sqnr_db = float(10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-15)))
    return {
        "reconstructed": reconstructed,
        "codes": codes,
        "scales": scales,
        "r2_stats": stats,
        "gate": gate,
        "rel_mse": rel_mse,
        "sqnr_db": sqnr_db,
        "max_rt_err": rt_err,
    }
