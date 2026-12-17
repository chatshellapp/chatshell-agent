//! The mobile apps' web search: engine order, each engine's results page
//! and parser, and when to move on to the next engine.
//!
//! The engines bot-block plain HTTP clients, so the app loads each results
//! page in its browser ([`ResultsPageLoader`], a WebView); everything else
//! is decided here, the same on iOS and Android (and the same policy as
//! desktop's `search_with_fallback`).

use futures::future::BoxFuture;

use crate::web_search::{
    SearchResult, parse_bing_results, parse_duckduckgo_results, parse_yahoo_results,
};

/// A search engine the apps scrape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SearchEngine {
    DuckDuckGo,
    Yahoo,
    Bing,
}

impl SearchEngine {
    pub const ALL: [SearchEngine; 3] = [Self::DuckDuckGo, Self::Yahoo, Self::Bing];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::DuckDuckGo => "DuckDuckGo",
            Self::Yahoo => "Yahoo",
            Self::Bing => "Bing",
        }
    }

    /// The results page for `query`.
    pub fn results_url(self, query: &str) -> String {
        let q = urlencoding::encode(query);
        match self {
            Self::DuckDuckGo => format!("https://html.duckduckgo.com/html/?q={q}"),
            Self::Yahoo => format!("https://search.yahoo.com/search?p={q}"),
            // `mkt`/`cc` make Bing return unrelated results; `setlang=en`
            // keeps the page language stable (the desktop request URL).
            Self::Bing => format!("https://www.bing.com/search?q={q}&adlt=moderate&setlang=en"),
        }
    }

    /// At most `max` results from a results page, absolute http(s) links only.
    pub fn parse(self, html: &str, max: usize) -> Vec<SearchResult> {
        let results = match self {
            Self::DuckDuckGo => parse_duckduckgo_results(html, max),
            Self::Yahoo => parse_yahoo_results(html, max),
            Self::Bing => parse_bing_results(html, max),
        };
        results
            .into_iter()
            .filter(|r| {
                url::Url::parse(&r.url).is_ok_and(|u| matches!(u.scheme(), "http" | "https"))
            })
            .collect()
    }

    /// `preferred` first, then the others.
    pub fn fallback_order(preferred: SearchEngine) -> Vec<SearchEngine> {
        std::iter::once(preferred)
            .chain(Self::ALL.into_iter().filter(|e| *e != preferred))
            .collect()
    }
}

/// Loads a results page in the app's browser. Resolves with the page's
/// HTML, or the reason it could not load (unreachable, timed out).
pub trait ResultsPageLoader: Send + Sync {
    fn load(&self, url: String, timeout_secs: u64) -> BoxFuture<'static, Result<String, String>>;
}

/// An engine that did not answer the query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineFailure {
    pub engine: SearchEngine,
    pub reason: String,
}

/// The engine that answered (or the last one that came back empty when
/// all did) and the engines tried before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchOutcome {
    pub engine: SearchEngine,
    pub results: Vec<SearchResult>,
    pub failures: Vec<EngineFailure>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SearchError {
    #[error("The search query is empty")]
    InvalidQuery,
    /// Every engine failed (none merely came back empty).
    #[error("All search engines failed")]
    AllEnginesFailed(Vec<EngineFailure>),
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub max_results: usize,
    pub timeout_secs: u64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            max_results: 10,
            timeout_secs: 30,
        }
    }
}

/// Search `engine` alone.
pub async fn search_engine(
    engine: SearchEngine,
    query: &str,
    options: &SearchOptions,
    loader: &dyn ResultsPageLoader,
) -> Result<Vec<SearchResult>, String> {
    let html = loader
        .load(engine.results_url(query), options.timeout_secs)
        .await
        .map_err(|reason| format!("{} is unreachable: {reason}", engine.display_name()))?;
    Ok(engine.parse(&html, options.max_results))
}

/// Search with engine fallback: an engine that fails or returns nothing is
/// followed by the next one, so an empty result list means every engine
/// came back empty.
pub async fn search_with_fallback(
    query: &str,
    preferred: SearchEngine,
    options: &SearchOptions,
    loader: &dyn ResultsPageLoader,
) -> Result<SearchOutcome, SearchError> {
    let query = query.trim();
    if query.is_empty() {
        return Err(SearchError::InvalidQuery);
    }
    let mut failures = Vec::new();
    let mut last_empty = None;
    for engine in SearchEngine::fallback_order(preferred) {
        match search_engine(engine, query, options, loader).await {
            Ok(results) if !results.is_empty() => {
                return Ok(SearchOutcome {
                    engine,
                    results,
                    failures,
                });
            }
            Ok(_) => {
                failures.push(EngineFailure {
                    engine,
                    reason: "no results".into(),
                });
                last_empty = Some(engine);
            }
            Err(reason) => failures.push(EngineFailure { engine, reason }),
        }
    }
    match last_empty {
        Some(engine) => Ok(SearchOutcome {
            engine,
            results: Vec::new(),
            failures,
        }),
        None => Err(SearchError::AllEnginesFailed(failures)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    const DDG_PAGE: &str = r#"<div class="result results_links web-result"><div class="links_main">
        <h2 class="result__title"><a class="result__a" href="https://www.rust-lang.org/">Rust</a></h2>
        <a class="result__snippet">A language empowering everyone.</a></div></div>"#;

    /// Answers each engine's page from `pages` (by engine), failing others.
    struct Pages {
        pages: HashMap<SearchEngine, Result<&'static str, &'static str>>,
        loaded: Mutex<Vec<String>>,
    }

    impl ResultsPageLoader for Pages {
        fn load(&self, url: String, _t: u64) -> BoxFuture<'static, Result<String, String>> {
            self.loaded.lock().unwrap().push(url.clone());
            let engine = SearchEngine::ALL
                .into_iter()
                .find(|e| url.starts_with(&e.results_url("")[..20]))
                .unwrap();
            let page = self
                .pages
                .get(&engine)
                .copied()
                .unwrap_or(Err("timed out"))
                .map(str::to_string)
                .map_err(str::to_string);
            Box::pin(async move { page })
        }
    }

    fn pages(entries: &[(SearchEngine, Result<&'static str, &'static str>)]) -> Pages {
        Pages {
            pages: entries.iter().copied().collect(),
            loaded: Mutex::new(Vec::new()),
        }
    }

    #[tokio::test]
    async fn the_preferred_engine_answers_first() {
        let loader = pages(&[(SearchEngine::DuckDuckGo, Ok(DDG_PAGE))]);
        let outcome = search_with_fallback(
            "rust lang",
            SearchEngine::DuckDuckGo,
            &SearchOptions::default(),
            &loader,
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        assert_eq!(outcome.results[0].url, "https://www.rust-lang.org/");
        assert!(outcome.failures.is_empty());
        assert_eq!(
            loader.loaded.lock().unwrap().as_slice(),
            ["https://html.duckduckgo.com/html/?q=rust%20lang"]
        );
    }

    #[tokio::test]
    async fn failing_and_empty_engines_fall_through_in_order() {
        let loader = pages(&[
            (SearchEngine::Bing, Err("blocked")),
            (SearchEngine::Yahoo, Ok("<html></html>")),
            (SearchEngine::DuckDuckGo, Ok(DDG_PAGE)),
        ]);
        let outcome = search_with_fallback(
            "rust",
            SearchEngine::Bing,
            &SearchOptions::default(),
            &loader,
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        let tried: Vec<_> = outcome.failures.iter().map(|f| f.engine).collect();
        assert_eq!(tried, [SearchEngine::Bing]);
        assert!(
            outcome.failures[0]
                .reason
                .contains("Bing is unreachable: blocked")
        );

        let outcome = search_with_fallback(
            "rust",
            SearchEngine::Yahoo,
            &SearchOptions::default(),
            &loader,
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        let tried: Vec<_> = outcome.failures.iter().map(|f| f.engine).collect();
        assert_eq!(tried, [SearchEngine::Yahoo]);
        assert_eq!(outcome.failures[0].reason, "no results");
    }

    #[tokio::test]
    async fn all_empty_is_an_empty_answer_and_all_failing_an_error() {
        let empty = pages(&[
            (SearchEngine::DuckDuckGo, Ok("")),
            (SearchEngine::Yahoo, Err("down")),
            (SearchEngine::Bing, Err("down")),
        ]);
        let outcome =
            search_with_fallback("q", SearchEngine::Bing, &SearchOptions::default(), &empty)
                .await
                .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        assert!(outcome.results.is_empty());

        let failing = pages(&[]);
        match search_with_fallback(
            "q",
            SearchEngine::Yahoo,
            &SearchOptions::default(),
            &failing,
        )
        .await
        {
            Err(SearchError::AllEnginesFailed(failures)) => assert_eq!(failures.len(), 3),
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn a_blank_query_runs_no_engine() {
        let loader = pages(&[]);
        assert_eq!(
            search_with_fallback("  ", SearchEngine::Bing, &SearchOptions::default(), &loader)
                .await,
            Err(SearchError::InvalidQuery)
        );
        assert!(loader.loaded.lock().unwrap().is_empty());
    }
}
