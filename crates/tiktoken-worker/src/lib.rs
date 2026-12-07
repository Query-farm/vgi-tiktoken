//! The `tiktoken` VGI worker (library).
//!
//! Function registration and catalog metadata live here so both entrypoints
//! share them verbatim: `main.rs` (the native binary, stdio/HTTP transport) and
//! the `tiktoken-wasm` crate (the browser build, which serves the same `Worker`
//! over a SharedArrayBuffer byte channel instead).
//!
//! A standalone binary that DuckDB launches and talks to over Apache Arrow IPC
//! (`ATTACH 'tiktoken' (TYPE vgi, LOCATION '…')`). It brings exact LLM token
//! counting and token-aware text chunking to SQL under the catalog `tiktoken`,
//! schema `main`.
//!
//! The pure tokenization engine (wrapping `tiktoken-rs`, which bundles the BPE
//! encodings — no network) lives in `tiktoken.rs`; the `scalar/` modules are
//! thin Arrow adapters over it.

mod arrow_io;
mod encodings;
mod meta;
mod scalar;
pub mod tiktoken;

use vgi::catalog::{CatSchema, CatalogModel};
use vgi::Worker;

/// Worker version string, surfaced as the catalog's `implementation_version`.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Catalog + schema metadata (description, provenance) surfaced to DuckDB and
/// the `vgi-lint` metadata-quality linter. The function objects themselves are
/// served from the registered scalars; this only adds catalog/schema-level
/// comments and tags.
fn catalog_metadata(name: &str) -> CatalogModel {
    CatalogModel {
        name: name.to_string(),
        comment: Some(
            "Exact LLM token counting and token-aware text chunking, powered by tiktoken-rs."
                .to_string(),
        ),
        tags: vec![
            ("vgi.title".to_string(), "Tiktoken Tokenizer".to_string()),
            (
                "vgi.subtitle".to_string(),
                "Count, tokenize, truncate and chunk text using exact OpenAI BPE token counts."
                    .to_string(),
            ),
            (
                "vgi.keywords".to_string(),
                meta::keywords_json(&[
                    "tiktoken",
                    "tokens",
                    "token counting",
                    "tokenize",
                    "bpe",
                    "encoding",
                    "cl100k_base",
                    "o200k_base",
                    "llm",
                    "gpt-4",
                    "gpt-4o",
                    "context window",
                    "prompt budget",
                    "chunking",
                    "rag",
                    "truncate",
                ]),
            ),
            (
                "vgi.doc_llm".to_string(),
                "Count exact LLM tokens for text, tokenize text to BPE token ids, map a model \
                 name to its tiktoken encoding, truncate text to a token budget, and split text \
                 into token-bounded (optionally overlapping) chunks for RAG. Encodings are \
                 OpenAI's BPE families (cl100k_base for GPT-4/3.5, o200k_base for GPT-4o, plus \
                 p50k_base / r50k_base / o200k_harmony) and are bundled into the worker — no \
                 network access. Use to budget prompts/context windows, estimate API token cost, \
                 and chunk documents before embedding."
                    .to_string(),
            ),
            (
                "vgi.doc_md".to_string(),
                "# tiktoken — Count LLM Tokens & Chunk Text in SQL\n\n\
                 ![OpenAI logo](https://upload.wikimedia.org/wikipedia/commons/thumb/a/a0/OpenAI_wordmark_2017.svg/330px-OpenAI_wordmark_2017.svg.png)\n\n\
                 **Count LLM tokens, tokenize text, and split documents into token-bounded chunks \
                 directly in DuckDB SQL** — exact OpenAI-compatible BPE token counting and \
                 token-aware text chunking for prompt budgeting, API cost estimation, and \
                 retrieval-augmented generation (RAG), with no Python and no network calls.\n\n\
                 This extension is for anyone who needs to know exactly how many tokens a piece of \
                 text will consume before sending it to a large language model. Instead of \
                 approximating with character or word counts, `tiktoken` computes the *real* token \
                 count using the same byte-pair-encoding (BPE) vocabularies that OpenAI's GPT models \
                 use. That makes it ideal for staying within context-window limits, estimating the \
                 cost of an API call, deduplicating or filtering rows by token length, and preparing \
                 large corpora for embedding pipelines — all from ordinary SQL over your existing \
                 tables.\n\n\
                 Under the hood the worker wraps the Rust crate \
                 [`tiktoken-rs`](https://github.com/zurawiki/tiktoken-rs) \
                 ([docs](https://docs.rs/tiktoken-rs)), a fast, pure-Rust port of OpenAI's \
                 [`tiktoken`](https://github.com/openai/tiktoken) tokenizer. The BPE encodings are \
                 **bundled into the binary** and built lazily on first use, so token counting works \
                 fully offline with no model download. The supported encodings cover every modern \
                 OpenAI model family: `cl100k_base` (GPT-4 / GPT-3.5), `o200k_base` (GPT-4o), \
                 `p50k_base`, `r50k_base`, and `o200k_harmony`. Results are exact and deterministic, \
                 so the same text always yields the same count and the same token-id sequence.\n\n\
                 The worker exposes a small, composable set of scalar SQL functions in the \
                 `tiktoken.main` schema, covering the everyday token-oriented tasks: getting an \
                 exact token count for a \
                 string, returning the raw BPE token ids as an `INTEGER[]`, mapping a model name \
                 (e.g. `'gpt-4o'`) to its encoding name, clipping text to a fixed token budget, and \
                 splitting text into token-bounded, optionally overlapping windows that make ideal \
                 RAG chunks before embedding. Each text function offers a default-encoding form \
                 (`cl100k_base`) and a model-aware form that accepts a model or encoding name; \
                 unknown model names return `NULL`, and `NULL` input flows through to `NULL`. Built \
                 and maintained by [Query.Farm](https://query.farm)."
                    .to_string(),
            ),
            ("vgi.author".to_string(), "Query.Farm".to_string()),
            (
                "vgi.copyright".to_string(),
                "Copyright 2026 Query Farm LLC - https://query.farm".to_string(),
            ),
            ("vgi.license".to_string(), "MIT".to_string()),
            (
                "vgi.support_contact".to_string(),
                "https://github.com/Query-farm/vgi-tiktoken/issues".to_string(),
            ),
            (
                "vgi.support_policy_url".to_string(),
                "https://github.com/Query-farm/vgi-tiktoken/blob/main/README.md".to_string(),
            ),
            // VGI152: an analyst-task suite so `vgi-lint simulate` can measure how
            // well an agent actually drives this worker. Each task is a natural
            // prompt; only name/prompt ride this tag (VGI416) and the canonical
            // `reference_sql` graders live in vgi-agent-tests.yaml at the repo
            // root, keyed by task name. Every task is deterministic and
            // self-contained (tiktoken is exact and bundles its encodings), so none
            // needs external fixtures.
            (
                "vgi.agent_test_tasks".to_string(),
                r#"[
  {"name": "discover_encodings", "prompt": "List the bundled encodings and their aliases, ordered by encoding name."},
  {"name": "count_default_encoding", "prompt": "How many GPT-4 / GPT-3.5 (cl100k_base) tokens are in the text 'hello world'? Return the count in a column named token_count."},
  {"name": "count_for_model", "prompt": "Using the tokenizer for the model 'gpt-4o', how many tokens are in the text 'hello world'? Return the count in a column named token_count."},
  {"name": "encoding_for_model", "prompt": "Which tiktoken encoding does the model 'gpt-4o' use? Return the encoding name in a column named encoding."},
  {"name": "tokenize_ids", "prompt": "Return the raw cl100k_base BPE token ids for the text 'hello world' as an integer array in a column named token_ids."},
  {"name": "truncate_to_budget", "prompt": "Truncate the text 'The quick brown fox jumps over the lazy dog.' to its first 5 cl100k_base tokens and return the resulting string in a column named clipped."},
  {"name": "chunk_count", "prompt": "Split the text 'The quick brown fox jumps over the lazy dog.' into chunks of at most 5 tokens (cl100k_base) and return how many chunks result, in a column named chunk_count."},
  {"name": "overlap_embedding_cost", "prompt": "Split the text 'The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.' into windows of at most 6 cl100k_base tokens that overlap by 2 tokens, as you would before embedding. Return a single row with the number of windows in a column named chunk_count and the total cl100k_base token count summed over all windows (the embedding cost, overlap included) in a column named total_tokens, both as BIGINT."},
  {"name": "cheapest_model", "prompt": "Of the models 'gpt-4o', 'gpt-4' and 'text-davinci-003', which one encodes the text 'Привет, мир! Как дела сегодня?' in the fewest tokens? Return a single row with the model name in a column named model and its token count in a column named token_count."}
]"#
                .to_string(),
            ),
        ],
        source_url: Some("https://github.com/Query-farm/vgi-tiktoken".to_string()),
        // The running worker build, surfaced by `vgi_catalogs()` — an agent reads
        // it without spending a query, and it can never drift from the binary.
        // (This replaces a former `tiktoken_version()` scalar.)
        implementation_version: Some(version().to_string()),
        schemas: vec![CatSchema {
            name: "main".to_string(),
            path: Vec::new(),
            comment: Some(
                "LLM token counting and token-aware text chunking functions.".to_string(),
            ),
            tags: vec![
                ("vgi.title".to_string(), "Token Functions".to_string()),
                (
                    "vgi.keywords".to_string(),
                    meta::keywords_json(&[
                        "tiktoken",
                        "tokens",
                        "count_tokens",
                        "tokenize",
                        "encoding_for_model",
                        "truncate_to_tokens",
                        "chunk_by_tokens",
                        "bpe",
                        "cl100k_base",
                        "o200k_base",
                        "context window",
                        "rag chunking",
                    ]),
                ),
                // VGI123 classifying tags (bare keys: domain/category/topic) for faceting.
                ("domain".to_string(), "llm".to_string()),
                ("category".to_string(), "tokenization".to_string()),
                ("topic".to_string(), "token-counting-and-chunking".to_string()),
                // VGI413: the schema's category registry — an ordered list of the
                // navigation sections its objects are grouped into. Each function
                // carries a `vgi.category` naming one of these.
                (
                    "vgi.categories".to_string(),
                    r#"[
  {"name": "count", "description": "Count the exact number of LLM tokens in text."},
  {"name": "tokenize", "description": "Convert text into its raw BPE token ids."},
  {"name": "shape", "description": "Fit text to a token budget by truncating it or splitting it into token-bounded chunks for RAG."},
  {"name": "reference", "description": "Map model names to tiktoken encodings and inspect the worker build."}
]"#
                    .to_string(),
                ),
                // VGI139: per-object source_url is omitted; provenance lives only
                // on the catalog object (see `source_url` above).
                (
                    "vgi.doc_llm".to_string(),
                    "Token-aware text functions over Apache Arrow. They compute exact LLM token \
                     counts, expose the raw BPE token ids of a string, clip text to a fixed token \
                     budget, split text into token-bounded (optionally overlapping) RAG windows, \
                     and map model names to their tiktoken encodings. Each text function has a \
                     default-encoding form (cl100k_base) and a model-arity form that resolves a \
                     model or encoding name. Unknown models return NULL; NULL text flows through \
                     to NULL."
                        .to_string(),
                ),
                (
                    "vgi.doc_md".to_string(),
                    "## tiktoken.main\n\nThe primary schema of the tiktoken worker. It brings \
                     **exact LLM token counting** and **token-aware text chunking** to DuckDB SQL \
                     over Apache Arrow, grouped into a few areas: **counting** tokens, \
                     **tokenizing** text into raw BPE ids, **shaping** text to fit a token budget, \
                     and **reference** lookups that map a model name to its encoding and report \
                     the worker build.\n\nThe default encoding is `cl100k_base` (GPT-4 / GPT-3.5); \
                     pass a model name (e.g. `gpt-4o`) to select another. Encodings are bundled \
                     into the binary, so token counting is exact, deterministic, and needs no \
                     network access."
                        .to_string(),
                ),
                // VGI506/VGI515: representative example queries for the schema, as
                // a JSON list of {"description", "sql"} objects so each carries a
                // human-readable description.
                (
                    "vgi.example_queries".to_string(),
                    meta::example_queries_json(&[
                        (
                            "Count the GPT-4/3.5 (cl100k_base) tokens in a sentence.",
                            "SELECT tiktoken.main.count_tokens('The quick brown fox jumps over the lazy dog.');",
                        ),
                        (
                            "Count tokens with a specific model's encoding (gpt-4o uses o200k_base).",
                            "SELECT tiktoken.main.count_tokens('Summarize this prompt.', 'gpt-4o');",
                        ),
                        (
                            "Get the raw BPE token ids of a string under the default encoding.",
                            "SELECT tiktoken.main.tokenize('tiktoken is great!');",
                        ),
                        (
                            "Look up which tiktoken encoding a model uses.",
                            "SELECT tiktoken.main.encoding_for_model('gpt-4o');",
                        ),
                        (
                            "Clip text to its first 5 cl100k_base tokens, decoded back to a string.",
                            "SELECT tiktoken.main.truncate_to_tokens('The quick brown fox jumps over the lazy dog.', 5);",
                        ),
                        (
                            "Split a document into non-overlapping 8-token chunks for embedding.",
                            "SELECT tiktoken.main.chunk_by_tokens('A long document to split before embedding.', 8);",
                        ),
                        meta::COMPOSED_CHUNK_TOKEN_COUNTS,
                        meta::COMPOSED_MODEL_COST_COMPARISON,
                        meta::COMPOSED_PROMPT_BUDGET,
                    ]),
                ),
            ],
            views: vec![encodings::view()],
            macros: Vec::new(),
            tables: Vec::new(),
        }],
        ..Default::default()
    }
}

/// The catalog name DuckDB sees in `ATTACH 'tiktoken' (TYPE vgi, …)`. Defaults
/// to `tiktoken`, but honors an explicit override so a test harness can rename
/// it. Also exports the variable so downstream SDK code observes the same
/// default.
pub fn catalog_name() -> String {
    if std::env::var_os("VGI_WORKER_CATALOG_NAME").is_none() {
        std::env::set_var("VGI_WORKER_CATALOG_NAME", "tiktoken");
    }
    std::env::var("VGI_WORKER_CATALOG_NAME").unwrap_or_else(|_| "tiktoken".to_string())
}

/// Build a fully-registered worker: every scalar function plus the catalog
/// metadata. Callers choose the transport — `run()` natively,
/// `serve_reader_writer()` in the browser.
pub fn build_worker() -> Worker {
    let name = catalog_name();
    let mut worker = Worker::new();
    scalar::register(&mut worker);
    worker.set_catalog(catalog_metadata(&name));
    worker
}
