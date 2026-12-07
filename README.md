<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Count LLM Tokens & Chunk Text for RAG in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-tiktoken/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-tiktoken/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-tiktoken/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-tiktoken?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/tiktoken/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-tiktoken</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **exact LLM token counting** and
**token-aware text chunking** to DuckDB over Apache Arrow, powered by
[`tiktoken-rs`](https://crates.io/crates/tiktoken-rs).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/tiktoken/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'tiktoken' AS tiktoken (
  TYPE vgi,
  LOCATION 'github-auto://Query-farm/vgi-tiktoken'
);

-- Count the GPT-4/3.5 (cl100k_base) tokens in a sentence.
SELECT tiktoken.main.count_tokens(
  'The quick brown fox jumps over the lazy dog.'
);

-- Count tokens with a specific model's encoding (gpt-4o uses o200k_base).
SELECT tiktoken.main.count_tokens('Summarize this prompt.', 'gpt-4o');

-- Get the raw BPE token ids of a string under the default encoding.
SELECT tiktoken.main.tokenize('tiktoken is great!');
```

## Documentation

- **[Orchard: Count LLM Tokens & Chunk Text for RAG](https://query.farm/products/orchard/connectors/tiktoken/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/tiktoken/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make test       # cargo unit/integration tests + SQL E2E
make test-unit  # cargo test --workspace
make test-sql   # build release worker + DuckDB sqllogictest suite (haybarn-unittest)
make lint       # clippy (deny warnings) + rustfmt --check
make fmt        # rustfmt the workspace
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm

### Discover encoding names

```sql
SELECT encoding, aliases, is_default FROM tiktoken.main.encodings ORDER BY encoding;
SELECT e.encoding, tiktoken.main.count_tokens('hello world', e.encoding) AS tokens
FROM tiktoken.main.encodings e ORDER BY e.encoding;
```

The lookup is generated from the worker's encoding registry and includes aliases
such as `gpt2`. Encoding names ignore ASCII case and surrounding whitespace.
The `model` argument also accepts model names; use `encoding_for_model` to resolve
those. Unknown names continue to return NULL. The lookup needs no network.
