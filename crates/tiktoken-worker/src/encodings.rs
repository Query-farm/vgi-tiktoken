//! SQL discovery derived from the same encoding registry used by the resolver.

use crate::tiktoken::{Encoding, DEFAULT_ENCODING};
use vgi::catalog::CatView;

pub fn view() -> CatView {
    let rows = Encoding::ALL
        .iter()
        .map(|encoding| {
            let aliases = encoding
                .aliases()
                .iter()
                .map(|a| format!("'{a}'"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "('{}', [{}], {})",
                encoding.name(),
                aliases,
                encoding.name() == DEFAULT_ENCODING
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let sql = "SELECT encoding, aliases, is_default FROM tiktoken.main.encodings ORDER BY encoding";
    let doc = "All encodings bundled in this worker, their accepted aliases (including the canonical name), and the default. Pass encoding or an alias to the model argument of count_tokens, tokenize, truncate_to_tokens or chunk_by_tokens. Encoding matching ignores ASCII case and outer whitespace. Model names are also accepted; use encoding_for_model(model) to resolve them. This table does not enumerate model names. Unknown names still return NULL.";
    let markdown = format!("## Bundled encodings\n\n{doc}\n\nThe lookup and resolver share one registry, so names reflect this worker build and need no network. Use the canonical encoding when storing tokenizer selections; the alias array also includes that canonical name. The default flag describes overloads where the model argument is omitted.");
    let mut tags = crate::meta::object_tags(
        "Bundled Encodings",
        doc,
        &markdown,
        &["encoding", "aliases", "tokenizer", "discovery"],
        "reference",
    );
    tags.push(("domain".into(), "llm".into()));
    tags.push((
        "vgi.example_queries".into(),
        crate::meta::example_queries_json(&[("Discover bundled encodings and aliases", sql), ("Compare token counts across bundled encodings", "SELECT e.encoding, tiktoken.main.count_tokens('hello world', e.encoding) AS tokens FROM tiktoken.main.encodings e ORDER BY e.encoding")]),
    ));
    tags.push(("vgi.executable_examples".into(),
        r#"[{"name":"default_encoding","description":"Discover the default encoding","sql":"SELECT encoding FROM tiktoken.main.encodings WHERE is_default ORDER BY encoding","expected_result":[{"encoding":"cl100k_base"}]}]"#.into()));
    CatView {
        name: "encodings".into(),
        definition: format!("SELECT * FROM (VALUES {rows}) AS e(encoding, aliases, is_default)"),
        comment: Some("Bundled tiktoken encodings and accepted aliases".into()),
        tags,
        column_comments: vec![
            (
                "encoding".into(),
                "Canonical encoding name accepted by text functions' model argument.".into(),
            ),
            (
                "aliases".into(),
                "Accepted encoding names; matching ignores ASCII case and outer whitespace.".into(),
            ),
            (
                "is_default".into(),
                "Whether functions with no model argument use this encoding.".into(),
            ),
        ],
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovered_names_resolve_including_case_and_whitespace() {
        for encoding in Encoding::ALL {
            assert_eq!(encoding.aliases()[0], encoding.name());
            for alias in encoding.aliases() {
                assert_eq!(
                    crate::tiktoken::resolve(&format!(" {} ", alias.to_uppercase())),
                    Some(encoding)
                );
            }
        }
        assert_eq!(crate::tiktoken::resolve("unknown-encoding"), None);
    }
}
