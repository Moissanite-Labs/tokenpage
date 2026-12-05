# SPDX-License-Identifier: MIT
"""Cross-script code-page taxonomy and Bayt al-Hikma morphological token grouping.

Pure-stdlib deterministic classifier partitioning Qwen/Qwen4-35B-A3B's 248,320-token
vocabulary (Apache-2.0) into 7 mutually exclusive script/domain code-pages and
morphological stem clusters, incorporating Arabic rasm normalization and dotless-rasm
homography collision measurement adapted from Foundation-0/bayt-al-hikma (Apache-2.0).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import unicodedata
from typing import Any, Dict, List, Mapping, Sequence, Tuple


QWEN4_VOCAB_SIZE = 248320
QWEN4_BASE_BPE_COUNT = 248044
QWEN4_ADDED_COUNT = 33
QWEN4_RESERVED_COUNT = 243

# Bayt al-Hikma Arabic rasm & stem regexes (Foundation-0/bayt-al-hikma, Apache-2.0)
AR_LETTER_RE = re.compile(r"[\u0621-\u063a\u0641-\u064a]")
DIAC_STRIP_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]")

FORBIDDEN_NUMEROLOGY_TOKENS: Tuple[str, ...] = (
    "abjad",
    "gematria",
    "digitsum",
    "base10",
    "miracle",
    "code19",
    "numerology",
)

AR_PREFIXES: Tuple[str, ...] = (
    "\u0648\u0627\u0644",
    "\u0641\u0627\u0644",
    "\u0628\u0627\u0644",
    "\u0643\u0627\u0644",
    "\u0644\u0644",
    "\u0627\u0644",
    "\u0648\u0628",
    "\u0641\u0628",
    "\u0648\u0644",
    "\u0641\u0644",
    "\u0648",
    "\u0641",
    "\u0628",
    "\u0643",
    "\u0644",
)

AR_SUFFIXES: Tuple[str, ...] = (
    "\u0647\u0645\u0627",
    "\u0647\u0645",
    "\u0647\u0646",
    "\u0643\u0645",
    "\u0643\u0646",
    "\u0646\u0627",
    "\u0647\u0627",
    "\u0648\u0646",
    "\u064a\u0646",
    "\u0627\u0646",
    "\u0627\u062a",
    "\u0648\u0627",
    "\u062a\u0645",
    "\u062a\u0646",
    "\u0646\u064a",
    "\u0647",
    "\u0643",
    "\u064a",
    "\u062a",
)

DOTLESS_RASM_MAP = str.maketrans({
    "\u0628": "\u066e",
    "\u062a": "\u066e",
    "\u062b": "\u066e",
    "\u0646": "\u066e",
    "\u064a": "\u066e",
    "\u062c": "\u062d",
    "\u062e": "\u062d",
    "\u0630": "\u062f",
    "\u0632": "\u0631",
    "\u0634": "\u0633",
    "\u0636": "\u0635",
    "\u0638": "\u0637",
    "\u063a": "\u0639",
    "\u0641": "\u066f",
    "\u0642": "\u066f",
})

CODE_PUNCT_MARKERS: Tuple[str, ...] = (
    "_", "->", "::", "=>", "&&", "||", "{", "}", "[", "]", "(", ")", ";",
    "#", "@", "$", "</", "/>", "//", "/*", "*/", "!=", "==", "<=", ">=",
    "+=", "-=", "*=", "/=", ":=", "<>", "~", "`", "|", "&",
)

CODE_KEYWORDS = frozenset({
    "def", "class", "return", "import", "from", "async", "await", "lambda",
    "yield", "elif", "except", "finally", "nonlocal", "global", "struct",
    "enum", "impl", "trait", "pub", "fn", "let", "mut", "match", "usize",
    "u8", "u16", "u32", "u64", "i32", "i64", "f32", "f64", "bool", "const",
    "static", "extern", "unsafe", "typedef", "sizeof", "nullptr", "template",
    "namespace", "typename", "void", "printf", "malloc", "calloc", "memcpy",
    "memset", "uint8", "uint16", "uint32", "uint64", "int32", "int64", "float32",
    "float64", "self", "cls", "init", "len", "str", "dict", "list", "tuple",
    "set", "none", "true", "false", "null", "undefined", "var", "function",
    "interface", "extends", "implements", "throws", "synchronized", "volatile",
    "println", "eprintln", "unwrap", "expect", "option", "result", "vec",
    "hashmap", "hashset", "arc", "mutex", "atomic", "slice", "iter", "into",
    "clone", "copy", "default", "debug", "display", "derive", "repr", "inline",
    "pragma", "include", "define", "ifdef", "endif", "elseif", "endforeach",
    "select", "varchar", "bigint", "join", "groupby", "orderby", "chmod",
    "mkdir", "grep", "curl", "sudo", "bash", "stdin", "stdout", "stderr",
    "argv", "argc", "errno", "ioctl", "mmap", "munmap", "pread", "pwrite",
    "sha256", "crc32", "utf8", "ascii", "json", "yaml", "toml", "html", "css",
    "http", "https", "grpc", "sql", "regex", "cuda", "ptx", "sass", "nvml",
})

LATEX_MATH_WORDS = frozenset({
    "theorem", "lemma", "corollary", "proposition", "proof", "qed", "begin",
    "end", "section", "subsection", "align", "equation", "frac", "sqrt",
    "sum", "prod", "int", "oint", "lim", "sup", "inf", "argmax", "argmin",
    "forall", "exists", "implies", "iff", "subset", "subseteq", "supset",
    "cup", "cap", "setminus", "cdot", "times", "otimes", "oplus", "circ",
    "nabla", "partial", "infty", "approx", "equiv", "cong", "sim", "leq",
    "geq", "neq", "pm", "mp", "alpha", "beta", "gamma", "delta", "epsilon",
    "varepsilon", "zeta", "eta", "theta", "vartheta", "iota", "kappa", "mu",
    "nu", "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi", "varphi",
    "chi", "psi", "omega", "mathbb", "mathcal", "mathrm", "mathbf", "operatorname",
    "det", "dim", "ker", "diag", "rank", "trace", "norm", "log", "exp", "sin",
    "cos", "tan", "sinh", "cosh", "tanh", "mod", "pmod", "gcd", "lcm",
})

CAMEL_RE = re.compile(r"^[a-z]+[A-Z][A-Za-z0-9]*$|^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$")
LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
DIGIT_ONLY_RE = re.compile(r"^[\s+\-.,:%$]*[0-9]+(?:[.,:_][0-9]+)*[\s%]*$")
MATH_ASCII_RE = re.compile(r"^[\s+\-*/=<>^%!]+$")

CODE_PAGES: Tuple[str, ...] = (
    "English_Latin_Prose",
    "Code_Identifiers_Ops",
    "Math_LaTeX_Digits",
    "Arabic_Semitic",
    "CJK_EastAsian",
    "European_Cyrillic_Indic_Other",
    "ByteFallback_Control_Special",
)

CODE_PAGE_TO_ID: Dict[str, int] = {cp: idx for idx, cp in enumerate(CODE_PAGES)}

_MAX_JSON_BYTES = 128 * 1024 * 1024
_MAX_INT_DIGITS = 4096


class TokGroupError(ValueError):
    """Fail-closed error carrying a machine-readable verification code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"[{self.code}] {self.message}")


def require_ok(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise TokGroupError(code, message)


def require_exact_int(val: Any, code: str, name: str) -> int:
    require_ok(type(val) is int, code, f"{name} must be exact int, got {type(val).__name__}")
    return int(val)


def enforce_zero_numerology_policy(names: Sequence[str]) -> None:
    """Reject forbidden pseudo-linguistic numerology features fail-closed."""
    for raw_name in names:
        cleaned = NON_ALNUM_RE.sub("", str(raw_name).lower())
        for tok in FORBIDDEN_NUMEROLOGY_TOKENS:
            if tok in cleaned:
                raise TokGroupError(
                    "FORBIDDEN_NUMEROLOGY_FEATURE",
                    f"forbidden feature name detected: {raw_name!r} (matched {tok!r})",
                )


def _open_regular_nofollow(path: Path, *, max_bytes: int) -> bytes:
    """Read a regular file safely without following symlinks at the leaf."""
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flag_val = getattr(os, flag_name, None)
        if flag_val is not None:
            flags |= int(flag_val)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise TokGroupError("FILE_OPEN_FAILED", f"{path.name}: {exc}") from exc
    try:
        st0 = os.fstat(fd)
        require_ok(stat.S_ISREG(st0.st_mode), "NOT_REGULAR_FILE", f"{path.name} is not a regular file")
        require_ok(0 <= st0.st_size <= max_bytes, "FILE_TOO_LARGE", f"{path.name} size {st0.st_size} > {max_bytes}")
        chunks: List[bytes] = []
        remaining = st0.st_size
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 4 * 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        st1 = os.fstat(fd)
        require_ok(
            stat.S_ISREG(st1.st_mode)
            and st1.st_dev == st0.st_dev
            and st1.st_ino == st0.st_ino
            and st1.st_size == st0.st_size,
            "FILE_MUTATED",
            f"{path.name} changed during read",
        )
        return b"".join(chunks)
    finally:
        os.close(fd)


def sha256_file(path: Path, *, max_bytes: int = 512 * 1024 * 1024) -> str:
    data = _open_regular_nofollow(path, max_bytes=max_bytes)
    return hashlib.sha256(data).hexdigest()


def _parse_int_bounded(raw: str) -> int:
    s = raw.lstrip("-")
    require_ok(len(s) <= _MAX_INT_DIGITS, "JSON_INT_DIGITS", f"integer exceeds {_MAX_INT_DIGITS} digits")
    return int(raw)


def _parse_float_finite(raw: str) -> float:
    val = float(raw)
    require_ok(math.isfinite(val), "JSON_NONFINITE", f"non-finite float literal: {raw!r}")
    if val == 0.0 and math.copysign(1.0, val) < 0.0:
        raise TokGroupError("JSON_NEG_ZERO", f"negative zero float literal rejected: {raw!r}")
    if val == 0.0 and any(ch in "123456789" for ch in raw.split("e")[0].split("E")[0]):
        raise TokGroupError("JSON_FLOAT_UNDERFLOW", f"underflowed float literal: {raw!r}")
    return val


def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise TokGroupError("JSON_DUP_KEY", f"duplicate key {k!r}")
        out[k] = v
    return out


def _reject_constant(tok: str) -> Any:
    raise TokGroupError("JSON_CONSTANT", f"forbidden JSON constant: {tok!r}")


def load_json_strict(path: Path, *, allow_crlf: bool = False) -> Any:
    """Fail-closed JSON loader rejecting duplicate keys, NaN/Inf, -0.0, underflow, and CR."""
    raw = _open_regular_nofollow(path, max_bytes=_MAX_JSON_BYTES)
    if not allow_crlf and b"\r" in raw:
        raise TokGroupError("JSON_CRLF", f"CR byte forbidden in {path.name}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TokGroupError("JSON_UTF8", f"{path.name}: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_dup_keys,
            parse_constant=_reject_constant,
            parse_int=_parse_int_bounded,
            parse_float=_parse_float_finite,
        )
    except TokGroupError:
        raise
    except (ValueError, TypeError) as exc:
        raise TokGroupError("JSON_PARSE", f"{path.name}: {exc}") from exc


def gpt2_unicode_to_bytes() -> Dict[str, int]:
    """Exact inverse of GPT-2/Qwen byte-level BPE unicode-to-byte alphabet."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def to_rasm_ar(text: str) -> str:
    """Normalize Arabic diacritics, alif variants, alif maqsura, and ta marbuta."""
    w = DIAC_STRIP_RE.sub("", text)
    w = (
        w.replace("\u0671", "\u0627")
        .replace("\u0623", "\u0627")
        .replace("\u0625", "\u0627")
        .replace("\u0622", "\u0627")
        .replace("\u0649", "\u064a")
        .replace("\u0629", "\u0647")
    )
    return "".join(AR_LETTER_RE.findall(w))


def light_stem_ar(text: str) -> str:
    """Morphological light stemmer on pointed Arabic rasm (preserves diacritic-free consonant dots)."""
    r = to_rasm_ar(text)
    if len(r) <= 3:
        return r
    for pref in AR_PREFIXES:
        if r.startswith(pref) and len(r) - len(pref) >= 3:
            r = r[len(pref):]
            break
    for suff in AR_SUFFIXES:
        if r.endswith(suff) and len(r) - len(suff) >= 3:
            r = r[:-len(suff)]
            break
    return r


def dotless_rasm_ar(text: str) -> str:
    """Dotless archigrapheme skeleton (used for homography collision audits; never replaces residual)."""
    return to_rasm_ar(text).translate(DOTLESS_RASM_MAP)


def light_stem_latin(word: str) -> str:
    """Deterministic suffix light-stemmer for English/Latin prose and code roots."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    for suff in ("ation", "ition", "ment", "ness", "able", "ible", "ings", "ingly", "edly"):
        if len(w) >= len(suff) + 3 and w.endswith(suff):
            return w[:-len(suff)]
    if len(w) >= 6 and w.endswith("ing"):
        base = w[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(w) >= 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) >= 5 and w.endswith("ied"):
        return w[:-3] + "y"
    if len(w) >= 5 and w.endswith("ed"):
        base = w[:-2]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(w) >= 5 and w.endswith("es"):
        return w[:-2]
    if len(w) >= 5 and w.endswith("ly"):
        return w[:-2]
    if len(w) >= 5 and w.endswith("er"):
        return w[:-2]
    if len(w) >= 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def has_arabic_semitic(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (
            0x0590 <= cp <= 0x07BF
            or 0x08A0 <= cp <= 0x08FF
            or 0xFB50 <= cp <= 0xFDFF
            or 0xFE70 <= cp <= 0xFEFF
        ):
            return True
    return False


def has_cjk(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (
            0x3000 <= cp <= 0x31FF
            or 0x3400 <= cp <= 0x4DBF
            or 0x4E00 <= cp <= 0x9FFF
            or 0xAC00 <= cp <= 0xD7AF
            or 0x1100 <= cp <= 0x11FF
            or 0xFF00 <= cp <= 0xFFEF
            or 0x20000 <= cp <= 0x2CEAF
        ):
            return True
    return False


def has_unicode_math(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (
            0x0370 <= cp <= 0x03FF
            or 0x2070 <= cp <= 0x209F
            or 0x2190 <= cp <= 0x23FF
            or 0x27C0 <= cp <= 0x27FF
            or 0x2900 <= cp <= 0x2AFF
            or 0x1D400 <= cp <= 0x1D7FF
        ):
            return True
    return False


def classify_qwen4_token(tid: int, raw: bytes | None, special_label: str | None) -> Tuple[str, str]:
    """Deterministically assign (codepage, cluster_key) for one tokenizer entry."""
    require_exact_int(tid, "TOKEN_ID_TYPE", "tid")
    require_ok(tid >= 0, "TOKEN_ID_NEG", f"tid must be >= 0, got {tid}")

    if special_label is not None or raw is None:
        return "ByteFallback_Control_Special", f"special:{tid // 32}"

    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        lead = raw[0] >> 4 if raw else 0
        return "ByteFallback_Control_Special", f"byte_fallback:0x{lead:x}"

    if not s or s.strip() == "" or any(ord(ch) < 32 or ord(ch) == 127 for ch in s):
        if "\n" in s or "\r" in s:
            return "ByteFallback_Control_Special", "ws:newline"
        if "\t" in s:
            return "ByteFallback_Control_Special", "ws:tab"
        if s.strip() == "":
            return "ByteFallback_Control_Special", f"ws:space_{min(len(s), 8)}"
        return "ByteFallback_Control_Special", f"ctrl:0x{ord(s[0]):02x}"

    if has_arabic_semitic(s):
        stem = light_stem_ar(s)
        if stem:
            return "Arabic_Semitic", f"ar:{stem[:5]}"
        return "Arabic_Semitic", f"ar_sym:{ord(s[0]) >> 4}"

    if has_cjk(s):
        head = next((ch for ch in s if ord(ch) >= 0x1100), s[0])
        cp = ord(head)
        if 0x4E00 <= cp <= 0x9FFF:
            return "CJK_EastAsian", f"han:{head}"
        if 0x3040 <= cp <= 0x30FF:
            return "CJK_EastAsian", f"kana:{cp >> 3}"
        if 0xAC00 <= cp <= 0xD7AF:
            choseong = (cp - 0xAC00) // 588
            return "CJK_EastAsian", f"hangul_c:{choseong}"
        return "CJK_EastAsian", f"cjk_other:{cp >> 5}"

    stripped = s.strip()
    latex_m = LATEX_CMD_RE.search(s)
    if (
        has_unicode_math(s)
        or latex_m is not None
        or DIGIT_ONLY_RE.match(s) is not None
        or MATH_ASCII_RE.match(s) is not None
        or stripped.lower() in LATEX_MATH_WORDS
    ):
        if DIGIT_ONLY_RE.match(s) is not None:
            digits = "".join(ch for ch in s if ch.isdigit())
            return "Math_LaTeX_Digits", f"num:len{min(len(digits), 4)}:{digits[:2]}"
        if latex_m is not None:
            cmd = latex_m.group(0).lower()
            return "Math_LaTeX_Digits", f"latex:{cmd[:6]}"
        if stripped.lower() in LATEX_MATH_WORDS:
            return "Math_LaTeX_Digits", f"mathw:{stripped.lower()[:6]}"
        if has_unicode_math(s):
            first_m = next((ch for ch in s if ord(ch) >= 0x0370), s[0])
            return "Math_LaTeX_Digits", f"umath:{ord(first_m) >> 4}"
        return "Math_LaTeX_Digits", f"math_op:{stripped[:3]}"

    if any(ord(ch) > 127 for ch in s):
        first_hi = next((ch for ch in s if ord(ch) > 127), s[0])
        block = ord(first_hi) >> 7
        norm = unicodedata.normalize("NFKC", stripped).lower()
        stem = norm[:4] if norm else "sym"
        return "European_Cyrillic_Indic_Other", f"eu_b{block}:{stem}"

    has_code_marker = any(m in s for m in CODE_PUNCT_MARKERS)
    is_camel = CAMEL_RE.match(stripped) is not None
    is_dot_attr = stripped.startswith(".") and len(stripped) > 1 and stripped[1].isalpha()
    lower_clean = stripped.lstrip("._-/").lower()
    if has_code_marker or is_camel or is_dot_attr or lower_clean in CODE_KEYWORDS:
        if any(ch.isalpha() for ch in stripped):
            core = stripped.lstrip("._/\\#$-@<>()[]{}:;,'\" ")
            parts = re.split(r"[_\-./:()\[\]{}<>,;]+", core)
            head_part = next((p for p in parts if p and any(c.isalpha() for c in p)), core)
            m_cam = re.match(r"^[A-Za-z][a-z]+", head_part)
            root_id = (m_cam.group(0) if m_cam else head_part).lower()
            return "Code_Identifiers_Ops", f"code:{light_stem_latin(root_id)[:6]}"
        return "Code_Identifiers_Ops", f"code_op:{stripped[:3]}"

    alpha = "".join(ch for ch in stripped if ch.isalpha())
    if alpha:
        stem = light_stem_latin(alpha)
        return "English_Latin_Prose", f"en:{stem[:6]}"
    return "English_Latin_Prose", f"en_punct:{stripped[:2]}"


def extract_qwen4_vocab_clusters(
    vocab_map: Mapping[str, int],
    added_map: Mapping[int, str],
    *,
    vocab_size: int = QWEN4_VOCAB_SIZE,
    base_bpe_count: int = QWEN4_BASE_BPE_COUNT,
) -> Dict[str, Any]:
    """Partition an entire byte-level BPE vocabulary into code-pages and clusters.

    Returns per-token parallel arrays, deterministic cluster IDs, code-page summary,
    and the Arabic pointed-rasm vs dotless-rasm homography collision audit.
    """
    require_exact_int(vocab_size, "VOCAB_SIZE_TYPE", "vocab_size")
    require_ok(vocab_size > 0, "VOCAB_SIZE_POS", "vocab_size must be > 0")
    enforce_zero_numerology_policy(CODE_PAGES)

    u2b = gpt2_unicode_to_bytes()
    id_to_raw: List[bytes | None] = [None] * vocab_size
    for tok_str, tid in vocab_map.items():
        require_exact_int(tid, "VOCAB_TID_TYPE", "tid")
        require_ok(0 <= tid < vocab_size, "VOCAB_TID_RANGE", f"tid {tid} out of range")
        id_to_raw[tid] = bytes(u2b[ch] for ch in tok_str)

    token_kind: List[str] = [""] * vocab_size
    byte_length: List[int] = [-1] * vocab_size
    is_valid_utf8: List[bool] = [False] * vocab_size
    codepage_of: List[str] = [""] * vocab_size
    codepage_id_of: List[int] = [0] * vocab_size
    cluster_key_of: List[str] = [""] * vocab_size
    ar_pointed_of: List[str] = [""] * vocab_size
    ar_dotless_of: List[str] = [""] * vocab_size

    cp_counts: Counter[str] = Counter()
    cp_clusters: Dict[str, Dict[str, List[int]]] = {cp: defaultdict(list) for cp in CODE_PAGES}

    ar_raw_set: set[str] = set()
    ar_pointed_set: set[str] = set()
    ar_light_stem_set: set[str] = set()
    ar_dotless_set: set[str] = set()
    ar_valid_count = 0

    for tid in range(vocab_size):
        raw = id_to_raw[tid]
        spec = added_map.get(tid) if tid >= base_bpe_count else None
        if tid < base_bpe_count and raw is not None:
            token_kind[tid] = "base_bpe"
            byte_length[tid] = len(raw)
            try:
                raw.decode("utf-8")
                is_valid_utf8[tid] = True
            except UnicodeDecodeError:
                is_valid_utf8[tid] = False
        elif spec is not None:
            token_kind[tid] = "added"
            byte_length[tid] = len(spec.encode("utf-8"))
            is_valid_utf8[tid] = True
        else:
            token_kind[tid] = "reserved"
            spec = f"<|reserved_token_{tid}|>"
            byte_length[tid] = -1
            is_valid_utf8[tid] = False

        cp, cl = classify_qwen4_token(tid, raw if token_kind[tid] == "base_bpe" else None, spec)
        codepage_of[tid] = cp
        codepage_id_of[tid] = CODE_PAGE_TO_ID[cp]
        cluster_key_of[tid] = cl
        cp_counts[cp] += 1
        cp_clusters[cp][cl].append(tid)

        if cp == "Arabic_Semitic" and raw is not None:
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                s = ""
            r_pt = to_rasm_ar(s)
            if r_pt:
                r_dl = dotless_rasm_ar(s)
                ar_pointed_of[tid] = r_pt
                ar_dotless_of[tid] = r_dl
                ar_valid_count += 1
                ar_raw_set.add(s.strip())
                ar_pointed_set.add(r_pt)
                ar_light_stem_set.add(light_stem_ar(s))
                ar_dotless_set.add(r_dl)

    require_ok(sum(cp_counts.values()) == vocab_size, "PARTITION_SUM", "codepage sum != vocab_size")

    # Deterministic global cluster numbering: largest clusters first, then codepage_id, then cluster_key
    cluster_entries: List[Tuple[int, int, str, List[int]]] = []
    for cp in CODE_PAGES:
        cp_id = CODE_PAGE_TO_ID[cp]
        for cl_key, tids in cp_clusters[cp].items():
            cluster_entries.append((len(tids), cp_id, cl_key, tids))
    cluster_entries.sort(key=lambda item: (-item[0], item[1], item[2]))

    cluster_id_of: List[int] = [0] * vocab_size
    cluster_size_of: List[int] = [0] * vocab_size
    for cid, (sz, _cp_id, _cl_key, tids) in enumerate(cluster_entries):
        for tid in tids:
            cluster_id_of[tid] = cid
            cluster_size_of[tid] = sz

    codepage_summary: Dict[str, Dict[str, Any]] = {}
    all_sizes: List[int] = []
    for cp in CODE_PAGES:
        sizes = sorted((len(v) for v in cp_clusters[cp].values()), reverse=True)
        all_sizes.extend(sizes)
        multi_tok = sum(sz for sz in sizes if sz >= 2)
        codepage_summary[cp] = {
            "codepage_id": CODE_PAGE_TO_ID[cp],
            "token_count": cp_counts[cp],
            "vocab_share_pct": round(100.0 * cp_counts[cp] / vocab_size, 3),
            "cluster_count": len(sizes),
            "multi_token_clusters": sum(1 for sz in sizes if sz >= 2),
            "multi_token_coverage_pct": round(100.0 * multi_tok / max(1, cp_counts[cp]), 2),
            "mean_cluster_size": round(cp_counts[cp] / max(1, len(sizes)), 2),
            "max_cluster_size": sizes[0] if sizes else 0,
        }

    total_clusters = len(all_sizes)
    multi_clusters = sum(1 for sz in all_sizes if sz >= 2)
    multi_tokens = sum(sz for sz in all_sizes if sz >= 2)
    sorted_sizes = sorted(all_sizes)
    median_size = sorted_sizes[total_clusters // 2] if total_clusters else 0

    pointed_n = len(ar_pointed_set)
    dotless_n = len(ar_dotless_set)
    light_n = len(ar_light_stem_set)
    dotless_collision_pct = round(100.0 * (pointed_n - dotless_n) / max(1, pointed_n), 2)
    light_reduction_x = round(len(ar_raw_set) / max(1, light_n), 3)

    return {
        "vocab_size": vocab_size,
        "token_kind": token_kind,
        "byte_length": byte_length,
        "is_valid_utf8": is_valid_utf8,
        "codepage_of": codepage_of,
        "codepage_id_of": codepage_id_of,
        "cluster_key_of": cluster_key_of,
        "cluster_id_of": cluster_id_of,
        "cluster_size_of": cluster_size_of,
        "ar_pointed_of": ar_pointed_of,
        "ar_dotless_of": ar_dotless_of,
        "cp_clusters": cp_clusters,
        "summary": {
            "vocab_size": vocab_size,
            "total_clusters": total_clusters,
            "multi_token_clusters": multi_clusters,
            "multi_token_count": multi_tokens,
            "multi_token_coverage_pct": round(100.0 * multi_tokens / vocab_size, 2),
            "mean_cluster_size": round(vocab_size / max(1, total_clusters), 2),
            "median_cluster_size": median_size,
            "max_cluster_size": sorted_sizes[-1] if sorted_sizes else 0,
            "code_pages": codepage_summary,
            "arabic_homography_audit": {
                "arabic_tokens_with_letters": ar_valid_count,
                "distinct_trimmed_forms": len(ar_raw_set),
                "distinct_pointed_rasm": pointed_n,
                "distinct_light_stems": light_n,
                "light_stem_reduction_x": light_reduction_x,
                "distinct_dotless_rasm": dotless_n,
                "dotless_rasm_collision_pct": dotless_collision_pct,
            },
        },
    }
