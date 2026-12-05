# tokenpage

Tokenizer research for agent-to-agent traffic.

A DOS code page was the table that mapped bytes to characters. A tokenizer is the modern version: the table that maps text to the tokens a model reads and bills for. This repo asks what that table should look like when most of the text is agents talking to agents.

## Why

[ABIOS](https://github.com/Moissanite-Labs/abios) compresses agent messages as far as today's tokenizers allow. Past that point the vocabulary is the bottleneck: dense symbols, ids and structured fields split into many tokens because the vocabulary was trained on human prose and code. We can't change the tokenizers of hosted models. We can change the tokenizers of open-weight models, measure the result, and publish evidence the labs can act on.

## What lives here

- Measurements of how current vocabularies (o200k, Llama, Qwen and others) tokenize agent traffic.
- Experiments on open-weight models: reserved protocol tokens, merges tuned for structured data, session-adaptive vocabularies.
- Reproducible benchmarks, with the model, tokenizer, date, accuracy, tokens, latency and cost of every run.
- Proposals written for model labs, each backed by results from this repo.
- Cross-language density: how much of the character savings of dense languages such as Chinese survives each tokenizer, and what would keep it.
- A symbolic agent language, where one symbol is one common idea, with a harness translator to and from human language. Tested as a hypothesis.

See [CHARTER.md](CHARTER.md) for scope, questions and success criteria.

## `tokenpage_ple`: Linguistic Code-Pages, Virtual-Page PLE Layout & `SLQW4PLE` ABI

The `tokenpage_ple` package extends logical script/domain code-pages onto physical OS `4 KiB` / `64 KiB` virtual memory pages for large Per-Layer Embedding (`PLE`) lookup tables, targeting `Qwen/Qwen4-35B-A3B` (`248,320` vocabulary, `38.15 GiB` Layer-2 n-gram PLE):

- **`tokenpage_ple/linguistic_grouping.py`**: Deterministic cross-script `7`-code-page partition and morphological clustering (`80.79%` of real Qwen4 tokens in `35,068` multi-token clusters, with Arabic pointed vs. dotless *rasm* homography audit showing `22.80%` dotless collision).
- **`tokenpage_ple/paging.py`**: Bijective `L0`/`L1`/`L2_pure`/`L2_plus` unigram permutations and N-Gram-Major `TokenPage` block packing (`10.03x-14.28x` `4 KiB` page reduction on calibration-covered n-grams).
- **`tokenpage_ple/slqw4ple.py`**: Shared 64-bit `SLQW4PLE` descriptor & 128-byte aligned `PLEOptHeaderV4` binary ABI, closed-form `GL(128)^16` sensitivity whitening, exact `256`-point shifted `D4+(1/2)^4` spherical ball (`D^1=D^3=0`), auto-gated centroid-residual coding (`R^2_adj >= 0.30`), and exact RLE/entropy residual accounting.
- **`scripts/build_qwen4_clusters.py`** & **`scripts/diagnose_real_qwen4_ple.py`**: Standalone cluster extractor and streaming GPU diagnostic (`~60-150 s` on real `layers.1.ple` safetensors before quantization).

See [docs/QWEN4_LINGUISTIC_PLE_TOKENPAGE.md](docs/QWEN4_LINGUISTIC_PLE_TOKENPAGE.md) for full methodology, real-tokenizer vs. synthetic-weight scope boundaries, and reproduction commands.

## Related

- [abios](https://github.com/Moissanite-Labs/abios): the message protocol this work extends.
- [nullmodem](https://github.com/Moissanite-Labs/nullmodem): agent communication below text, for models the harness controls.
- [bayt-al-hikma](https://github.com/Foundation-0/bayt-al-hikma): Arabic *rasm* and morphological clustering operators (Apache-2.0).
- [siliqwen](https://github.com/Moissanite-Labs/siliqwen): `.slqw v4` quantization packer and runtime consuming the `SLQW4PLE` ABI (Apache-2.0).
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): upstream tokenizer and PLE architecture specification (Apache-2.0).

## License

MIT (with upstream Apache-2.0 attributions for `Qwen/Qwen4-35B-A3B` and `Foundation-0/bayt-al-hikma`).
