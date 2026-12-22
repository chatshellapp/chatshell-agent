//! Results-page fixtures for the engine parsers (moved from desktop with
//! its search chain).

mod duckduckgo {
    use crate::web_search as core_search;

    #[test]
    fn test_extract_actual_url_redirect() {
        let href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=abc";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "https://example.com/page");
    }

    #[test]
    fn test_extract_actual_url_protocol_relative() {
        let href = "//example.com/page";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "https://example.com/page");
    }

    #[test]
    fn test_extract_actual_url_direct() {
        let href = "https://example.com/page";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "https://example.com/page");
    }

    // ---- parse_duckduckgo_results over realistic HTML fixtures ----

    #[test]
    fn test_parse_results_extracts_titles_urls_and_snippets() {
        let html = r#"
<!DOCTYPE html>
<html lang="en">
<head><title>rust language at DuckDuckGo</title></head>
<body>
<div class="results">
  <div class="result results_links results_links_deep web-result">
    <div class="links_main links_deep result__body">
      <h2 class="result__title">
        <a rel="nofollow" class="result__a"
           href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.rust-lang.org%2Flearn%3Fedition%3D2024&amp;rut=abc123">
          <span>The Rust</span> Programming Language - Learn Rust
        </a>
      </h2>
      <a class="result__snippet"
         href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.rust-lang.org%2Flearn&amp;rut=abc123">
        Empower everyone to build reliable and efficient software.
      </a>
      <div class="result__extras">
        <a class="result__url" href="https://duckduckgo.com">rust-lang.org</a>
      </div>
    </div>
  </div>
  <div class="result results_links results_links_deep web-result">
    <div class="links_main links_deep result__body">
      <h2 class="result__title">
        <a rel="nofollow" class="result__a"
           href="https://doc.rust-lang.org/book/title-page.html">
          The Rust Programming Language - The Rust Book
        </a>
      </h2>
      <a class="result__snippet" href="https://doc.rust-lang.org/book/title-page.html">
        This book fully documents the Rust programming language.
      </a>
    </div>
  </div>
</div>
</body>
</html>
"#;
        let results = core_search::parse_duckduckgo_results(html, 10);
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].title,
            "The Rust Programming Language - Learn Rust"
        );
        assert_eq!(
            results[0].url,
            "https://www.rust-lang.org/learn?edition=2024"
        );
        assert_eq!(
            results[0].snippet,
            "Empower everyone to build reliable and efficient software."
        );
        assert_eq!(
            results[1].title,
            "The Rust Programming Language - The Rust Book"
        );
        assert_eq!(
            results[1].url,
            "https://doc.rust-lang.org/book/title-page.html"
        );
        assert_eq!(
            results[1].snippet,
            "This book fully documents the Rust programming language."
        );
    }

    #[test]
    fn test_parse_results_keeps_result_with_missing_snippet() {
        let html = r#"
<div class="result">
    <a class="result__a" href="https://example.com/no-snippet">No Snippet Here</a>
</div>
"#;
        let results = core_search::parse_duckduckgo_results(html, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "No Snippet Here");
        assert_eq!(results[0].url, "https://example.com/no-snippet");
        assert_eq!(results[0].snippet, "");
    }

    #[test]
    fn test_parse_results_drops_result_without_href() {
        let html = r#"
<div class="result">
    <a class="result__a">Link With No URL Attribute</a>
    <a class="result__snippet">Snippet cannot save it</a>
</div>
"#;
        assert!(core_search::parse_duckduckgo_results(html, 5).is_empty());
    }

    #[test]
    fn test_parse_results_filters_internal_links_keeps_protocol_relative() {
        let html = r#"
<div class="result">
    <a class="result__a" href="/html/?q=internal">Internal Query Link</a>
</div>
<div class="result">
    <a class="result__a" href="//example.org/privacy">Protocol Relative</a>
</div>
"#;
        let results = core_search::parse_duckduckgo_results(html, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Protocol Relative");
        assert_eq!(results[0].url, "https://example.org/privacy");
    }

    #[test]
    fn test_parse_results_drops_empty_title_and_missing_title_link() {
        let html = r#"
<div class="result">
    <a class="result__a" href="https://example.com/blank-title">
    </a>
</div>
<div class="result">
    <a class="result__snippet">Snippet but no title link</a>
</div>
"#;
        assert!(core_search::parse_duckduckgo_results(html, 5).is_empty());
    }

    #[test]
    fn test_parse_results_keeps_ad_block_with_decoded_ad_target() {
        // Sponsored block as the html endpoint renders it: a y.js ad redirect
        // wrapping the landing page in uddg=. The parser has no ad filter, so
        // it flows through like an organic result with the target decoded.
        let html = r#"
<div class="result result--ad">
    <div class="links_main links_deep result__body">
        <h2 class="result__title">
            <a class="result__a"
               href="//duckduckgo.com/y.js?ad_domain=widgets.example&amp;ad_provider=bing&amp;uddg=https%3A%2F%2Fshop.example%2Fwidgets&amp;rut=xyz">
                Widgets - Official Store
            </a>
        </h2>
        <a class="result__snippet">Buy the official widget. Free shipping on all orders.</a>
    </div>
</div>
"#;
        let results = core_search::parse_duckduckgo_results(html, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Widgets - Official Store");
        assert_eq!(results[0].url, "https://shop.example/widgets");
        assert_eq!(
            results[0].snippet,
            "Buy the official widget. Free shipping on all orders."
        );
    }

    #[test]
    fn test_parse_results_empty_for_blank_no_result_and_challenge_pages() {
        assert!(core_search::parse_duckduckgo_results("", 5).is_empty());
        assert!(core_search::parse_duckduckgo_results("   \n\t  ", 5).is_empty());

        let no_results = r#"
<!DOCTYPE html>
<html lang="en">
<body>
<div class="no-results">
    <h1 class="no-results__header">No results</h1>
    <p>Your search - "zzqxjwv" - did not match any documents.</p>
    <p>Suggestions: make sure all words are spelled correctly.</p>
</div>
</body>
</html>
"#;
        assert!(core_search::parse_duckduckgo_results(no_results, 5).is_empty());

        let challenge = r#"
<!DOCTYPE html>
<html lang="en">
<body>
<div class="anomaly-notification">
    <p>If this persists, please let us know at duckduckgo.com/feedback.</p>
</div>
<form action="/html" method="post"><input type="hidden" name="kl" value="wt-wt"></form>
</body>
</html>
"#;
        assert!(core_search::parse_duckduckgo_results(challenge, 5).is_empty());
    }

    #[test]
    fn test_parse_results_max_applies_to_blocks_before_filtering() {
        let html = r#"
<div class="result"><a class="result__a" href="https://a.example">A</a></div>
<div class="result"><a class="result__snippet">no title link</a></div>
<div class="result"><a class="result__a" href="https://b.example">B</a></div>
<div class="result"><a class="result__a" href="https://c.example">C</a></div>
"#;
        // The limit slices result blocks before validation, so an invalid
        // block inside the window consumes one of the slots.
        let results = core_search::parse_duckduckgo_results(html, 3);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "A");
        assert_eq!(results[1].title, "B");

        assert!(core_search::parse_duckduckgo_results(html, 0).is_empty());
    }

    #[test]
    fn test_parse_results_preserves_cjk_text_and_decodes_paths() {
        // CJK fixture set covering Chinese, Japanese, and Korean together.
        let html = r#"
<div class="result">
    <a class="result__a"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fzh.wikipedia.org%2Fwiki%2F%E4%B8%AD%E6%96%87%E8%AF%AD%E8%A8%80&amp;rut=1">
        中文维基百科 - 语言条目
    </a>
    <a class="result__snippet">中文条目摘要文本</a>
</div>
<div class="result">
    <a class="result__a"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fja.wikipedia.org%2Fwiki%2F%E8%A8%80%E8%AA%9E&amp;rut=2">
        日本語タイトル - ウィキペディア
    </a>
    <a class="result__snippet">日本語のスニペットテキスト</a>
</div>
<div class="result">
    <a class="result__a" href="https://ko.wikipedia.org/wiki/언어">한국어 제목 - 위키백과</a>
    <a class="result__snippet">한국어 스니펫 텍스트</a>
</div>
"#;
        let results = core_search::parse_duckduckgo_results(html, 10);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].title, "中文维基百科 - 语言条目");
        assert_eq!(results[0].url, "https://zh.wikipedia.org/wiki/中文语言");
        assert_eq!(results[0].snippet, "中文条目摘要文本");
        assert_eq!(results[1].title, "日本語タイトル - ウィキペディア");
        assert_eq!(results[1].url, "https://ja.wikipedia.org/wiki/言語");
        assert_eq!(results[1].snippet, "日本語のスニペットテキスト");
        assert_eq!(results[2].title, "한국어 제목 - 위키백과");
        assert_eq!(results[2].url, "https://ko.wikipedia.org/wiki/언어");
        assert_eq!(results[2].snippet, "한국어 스니펫 텍스트");
    }

    // ---- resolve_duckduckgo_redirect_url decoding edge cases ----

    #[test]
    fn test_extract_actual_url_preserves_target_query_params() {
        let href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fsearch%3Fq%3Drust%26page%3D2&rut=abc";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "https://example.com/search?q=rust&page=2");
    }

    #[test]
    fn test_extract_actual_url_y_js_ad_redirect() {
        let href =
            "//duckduckgo.com/y.js?ad_domain=shop.example&uddg=https%3A%2F%2Fshop.example%2F&rut=x";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "https://shop.example/");
    }

    #[test]
    fn test_extract_actual_url_unencoded_target_params() {
        let href = "//duckduckgo.com/l/?uddg=https://example.com/docs?id=42";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "https://example.com/docs?id=42");
    }

    #[test]
    fn test_extract_actual_url_empty_uddg_falls_back_to_wrapper() {
        let href = "//duckduckgo.com/l/?uddg=&rut=abc";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "https://duckduckgo.com/l/?uddg=&rut=abc");
    }

    #[test]
    fn test_extract_actual_url_non_http_target_falls_back_to_wrapper() {
        let href = "//duckduckgo.com/l/?uddg=mailto%3Asupport%40example.com&rut=abc";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(
            result,
            "https://duckduckgo.com/l/?uddg=mailto%3Asupport%40example.com&rut=abc"
        );
    }

    #[test]
    fn test_extract_actual_url_relative_path_unchanged() {
        let href = "/html/?q=test";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "/html/?q=test");
    }

    #[test]
    fn test_extract_actual_url_plain_http_preserved() {
        let href = "http://example.com/insecure";
        let result = core_search::resolve_duckduckgo_redirect_url(href);
        assert_eq!(result, "http://example.com/insecure");
    }

    #[test]
    fn test_extract_actual_url_empty_href_stays_empty() {
        assert_eq!(core_search::resolve_duckduckgo_redirect_url(""), "");
    }
}

mod yahoo {
    use crate::web_search as core_search;

    #[test]
    fn test_extract_yahoo_redirect_url() {
        let href = "https://r.search.yahoo.com/_ylt=abc/RU=https%3A%2F%2Fexample.com%2Fpage/RK=0";
        let result = core_search::resolve_yahoo_redirect_url(href);
        assert_eq!(result, "https://example.com/page");
    }

    #[test]
    fn test_extract_yahoo_direct_url() {
        let href = "https://example.com/page";
        let result = core_search::resolve_yahoo_redirect_url(href);
        assert_eq!(result, "https://example.com/page");
    }

    #[test]
    fn test_resolve_yahoo_redirect_url_without_rk_terminator() {
        let href = "https://r.search.yahoo.com/_ylt=abc/RU=https%3A%2F%2Fexample.com%2Ftrailing";
        let result = core_search::resolve_yahoo_redirect_url(href);
        assert_eq!(result, "https://example.com/trailing");
    }

    #[test]
    fn test_resolve_yahoo_redirect_url_lowercase_hex_digits() {
        let href = "https://r.search.yahoo.com/_ylt=abc/RU=https%3a%2f%2fexample.com%2fpath/RK=0";
        let result = core_search::resolve_yahoo_redirect_url(href);
        assert_eq!(result, "https://example.com/path");
    }

    #[test]
    fn test_resolve_yahoo_redirect_url_non_http_scheme_falls_back() {
        // The decoded target is not an http(s) URL, so the wrapper is returned as-is.
        let href =
            "https://r.search.yahoo.com/_ylt=abc/RU=ftp%3A%2F%2Ffiles.example.com%2Fpub/RK=2";
        let result = core_search::resolve_yahoo_redirect_url(href);
        assert_eq!(result, href);
    }

    #[test]
    fn test_resolve_yahoo_redirect_url_without_ru_parameter() {
        let href = "https://r.search.yahoo.com/_ylt=abc/RV=abc123";
        let result = core_search::resolve_yahoo_redirect_url(href);
        assert_eq!(result, href);
    }

    #[test]
    fn test_resolve_yahoo_redirect_url_invalid_utf8_target_falls_back() {
        // %FF%FE decodes to bytes that are not valid UTF-8, so decoding fails.
        let href = "https://r.search.yahoo.com/_ylt=abc/RU=%FF%FE/RK=2";
        let result = core_search::resolve_yahoo_redirect_url(href);
        assert_eq!(result, href);
    }

    #[test]
    fn test_parse_yahoo_empty_html() {
        let results = core_search::parse_yahoo_results("<html></html>", 5);
        assert!(results.is_empty());
    }

    #[test]
    fn test_parse_yahoo_algo_sr_layout() {
        let html = r#"<html><body><div id="web"><ol>
<li>
<div class="algo-sr" data-uuid="7f3a2b91">
    <div class="compTitle">
        <h3 class="title">
            <a href="https://r.search.yahoo.com/_ylt=Avx1/RU=https%3A%2F%2Fwww.rust-lang.org%2F/RK=2/RO=Rust"
               class=" ac-algo" referrerpolicy="unsafe-url">Rust Programming Language</a>
        </h3>
    </div>
    <div class="compText"><p class="fz-ms">A language empowering everyone to build reliable software.</p></div>
</div>
</li>
<li>
<div class="algo-sr" data-uuid="9b1c4e07">
    <div class="compTitle">
        <h3 class="title"><a href="https://example.org/rust-docs" class=" ac-algo">Rust Documentation</a></h3>
    </div>
    <div class="compText"><p>Learn Rust with the full book, examples, and tools.</p></div>
</div>
</li>
</ol></div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Rust Programming Language");
        assert_eq!(results[0].url, "https://www.rust-lang.org/");
        assert_eq!(
            results[0].snippet,
            "A language empowering everyone to build reliable software."
        );
        assert_eq!(results[1].title, "Rust Documentation");
        assert_eq!(results[1].url, "https://example.org/rust-docs");
        assert_eq!(
            results[1].snippet,
            "Learn Rust with the full book, examples, and tools."
        );
    }

    #[test]
    fn test_parse_yahoo_dd_algo_layout() {
        let html = r#"<html><body><div id="web"><ol>
<li>
<div class="dd algo">
    <h3><a class=" ac-algo" href="https://r.search.yahoo.com/_ylt=b2/RU=https%3A%2F%2Fdoc.rust-lang.org%2Fcargo%2F/RK=0">Cargo, the Rust package manager</a></h3>
    <div class="compText"><p>Cargo is the Rust package manager. Cargo downloads your dependencies.</p></div>
</div>
</li>
</ol></div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Cargo, the Rust package manager");
        assert_eq!(results[0].url, "https://doc.rust-lang.org/cargo/");
        assert_eq!(
            results[0].snippet,
            "Cargo is the Rust package manager. Cargo downloads your dependencies."
        );
    }

    #[test]
    fn test_parse_yahoo_resolves_cjk_redirect_targets() {
        let html = r#"<html><body><div id="web">
<div class="algo">
    <h3><a class=" ac-algo" href="https://r.search.yahoo.com/_ylt=zh/RU=https%3A%2F%2Fzh.wikipedia.org%2Fwiki%2FRust%EF%BC%88%E7%BC%96%E7%A8%8B%E8%AF%AD%E8%A8%80%EF%BC%89/RK=2">Rust（编程语言） - 维基百科</a></h3>
    <div class="compText"><p>Rust 是一门系统级编程语言。</p></div>
</div>
<div class="algo">
    <h3><a class=" ac-algo" href="https://r.search.yahoo.com/_ylt=ja/RU=https%3A%2F%2Fja.wikipedia.org%2Fwiki%2FRust%EF%BC%88%E3%83%97%E3%83%AD%E3%82%B0%E3%83%A9%E3%83%9F%E3%83%B3%E3%82%B0%E8%A8%80%E8%AA%9E%EF%BC%89/RK=2">Rust（プログラミング言語） - Wikipedia</a></h3>
    <div class="compText"><p>Rust はシステムプログラミング言語です。</p></div>
</div>
<div class="algo">
    <h3><a class=" ac-algo" href="https://r.search.yahoo.com/_ylt=ko/RU=https%3A%2F%2Fko.wikipedia.org%2Fwiki%2FRust%28%ED%94%84%EB%A1%9C%EA%B7%B8%EB%9E%98%EB%B0%8D_%EC%96%B8%EC%96%B4%29/RK=2">Rust(프로그래밍 언어) - 위키백과</a></h3>
    <div class="compText"><p>Rust는 시스템 프로그래밍 언어입니다.</p></div>
</div>
</div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].title, "Rust（编程语言） - 维基百科");
        assert_eq!(
            results[0].url,
            "https://zh.wikipedia.org/wiki/Rust（编程语言）"
        );
        assert_eq!(results[0].snippet, "Rust 是一门系统级编程语言。");
        assert_eq!(results[1].title, "Rust（プログラミング言語） - Wikipedia");
        assert_eq!(
            results[1].url,
            "https://ja.wikipedia.org/wiki/Rust（プログラミング言語）"
        );
        assert_eq!(
            results[1].snippet,
            "Rust はシステムプログラミング言語です。"
        );
        assert_eq!(results[2].title, "Rust(프로그래밍 언어) - 위키백과");
        assert_eq!(
            results[2].url,
            "https://ko.wikipedia.org/wiki/Rust(프로그래밍_언어)"
        );
        assert_eq!(results[2].snippet, "Rust는 시스템 프로그래밍 언어입니다.");
    }

    /// Current Yahoo layout (captured December 2026): the link wraps a
    /// `div.p-abs` overlay (favicon, site name, breadcrumb) and the `h3`
    /// title, so the link text alone glues the site name and breadcrumb onto
    /// the title.
    #[test]
    fn test_parse_yahoo_title_excludes_site_overlay() {
        let html = r#"<html><body><div id="web"><ol><li>
<div class="dd algo algo-sr relsrch Sr"><div class="compTitle options-toggle"><a class="d-ib va-top mt-38 mb-4 mxw-100p" data-matarget="algo" href="https://rd.search.yahoo.com/_ylt=A2RQ;_ylu=Y29s/RV=2/RE=1799121928/RO=10/RU=https%3a%2f%2fen.wikipedia.org%2fwiki%2fRust_%28programming_language%29/RK=0/RS=RjpE-"><div  class="d-ib p-abs t-0 l-0 fz-13 lh-16 fc-dustygray wr-bw ls-n fw-m"><div class="thmb algo-favicon w-16 h-16"><img class="s-img" width="16" height="16" alt="" src="https://s.yimg.com/pv/static/search_favicon/images/40x40.png"/></div><span class="d-ib va-mid"><span class="fc-141414 d-b">Wikipedia</span>en.wikipedia.org › wiki › Rust_(programming_language)</span></div><h3 style="display:block" class="title fc-2015C2-imp pt-6 ivmt-6 mxw-100p"><span class="d-b fz-20 lh-24 tc ls-024 fw-500">Rust (programming language) - Wikipedia</span></h3></a></div><div class="compText aAbs"><p class="fc-dustygray fz-14 lh-22"> Rust is a<b> general-purpose programming language</b> that emphasizes performance. </p></div></div>
</li></ol></div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Rust (programming language) - Wikipedia");
        assert_eq!(
            results[0].url,
            "https://en.wikipedia.org/wiki/Rust_(programming_language)"
        );
        assert_eq!(
            results[0].snippet,
            "Rust is a general-purpose programming language that emphasizes performance."
        );
    }

    /// Older Yahoo layout: the link sits inside the `h3` and carries the
    /// display-URL overlay as a leading `span.p-abs`.
    #[test]
    fn test_parse_yahoo_title_excludes_inline_url_overlay() {
        let html = r#"<html><body><div id="web"><ol><li>
<div class="dd algo algo-sr Sr"><div class="compTitle options-toggle">
    <h3 class="title"><a class=" d-ib fz-20 lh-26 td-hu tc va-bot mxw-100p"
        href="https://r.search.yahoo.com/_ylt=x/RU=https%3A%2F%2Fwww.rust-lang.org%2F/RK=2/RS=y-"><span class=" d-ib p-abs t-0 l-0 fz-14 lh-20 fc-obsidian wr-bw ls-n pb-4">www.rust-lang.org</span>
        Rust Programming
        Language</a></h3>
</div><div class="compText"><p>A language empowering everyone.</p></div></div>
</li></ol></div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Rust Programming Language");
        assert_eq!(results[0].url, "https://www.rust-lang.org/");
    }

    #[test]
    fn test_parse_yahoo_skips_results_with_missing_fields() {
        let html = r#"<html><body><div id="web">
<div class="algo">
    <h3><a href="/sports/golf">Relative link only</a></h3>
    <div class="compText"><p>No absolute href, so the container is skipped.</p></div>
</div>
<div class="algo">
    <h3><a href="ftp://files.example.com/rust">Non-http scheme</a></h3>
    <div class="compText"><p>The link never qualifies as a title element.</p></div>
</div>
<div class="algo">
    <h3><a href="https://example.com/blank">   </a></h3>
    <div class="compText"><p>Whitespace-only title, skipped.</p></div>
</div>
<div class="algo">
    <h3><a href="https://example.com/no-snippet">Result without a snippet</a></h3>
</div>
</div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Result without a snippet");
        assert_eq!(results[0].url, "https://example.com/no-snippet");
        assert_eq!(results[0].snippet, "");
    }

    #[test]
    fn test_parse_yahoo_skips_internal_search_links() {
        let html = r#"<html><body><div id="web">
<div class="algo">
    <h3><a href="https://r.search.yahoo.com/_ylt=i/RU=https%3A%2F%2Fsearch.yahoo.com%2Fsearch%3Fp%3Drust%26fr%3Dyfp-t/RK=2">More results for rust</a></h3>
    <div class="compText"><p>Points back at Yahoo search itself, filtered out.</p></div>
</div>
<div class="algo">
    <h3><a href="https://r.search.yahoo.com/_ylt=j/RU=https%3A%2F%2Fwww.rust-lang.org%2Flearn/RK=2">Learn Rust - rust-lang.org</a></h3>
    <div class="compText"><p>External learning hub, kept as a result.</p></div>
</div>
</div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Learn Rust - rust-lang.org");
        assert_eq!(results[0].url, "https://www.rust-lang.org/learn");
        assert_eq!(
            results[0].snippet,
            "External learning hub, kept as a result."
        );
    }

    #[test]
    fn test_parse_yahoo_handles_sponsored_blocks() {
        // Sponsored placements resolve to ordinary external http targets, so the
        // shared parser extracts them exactly like organic hits.
        let html = r#"<html><body><div id="web">
<div class="algo">
    <div class="compTitle">
        <h3><a class=" ac-algo" href="https://r.search.yahoo.com/_ylt=s/RU=https%3A%2F%2Fadvertiser.example%2Fpromo%3Futm_source%3Dyahoo/RK=2">Sponsored - Rust course deal</a></h3>
    </div>
    <div class="compText"><p>Marketed placement extracted like an organic result.</p></div>
</div>
</div></body></html>"#;

        let results = core_search::parse_yahoo_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Sponsored - Rust course deal");
        assert_eq!(
            results[0].url,
            "https://advertiser.example/promo?utm_source=yahoo"
        );
        assert_eq!(
            results[0].snippet,
            "Marketed placement extracted like an organic result."
        );
    }

    #[test]
    fn test_parse_yahoo_no_results_page() {
        let html = r#"<html><body><div id="web">
<div class="compNoResults">
    <h3>No results found for "qwzxvjkwer"</h3>
    <p>Check your spelling or try more general keywords.</p>
</div>
<div class="compPagination"><a href="https://search.yahoo.com/search?p=qwzxvjkwer&amp;b=1">1</a></div>
</div></body></html>"#;

        assert!(core_search::parse_yahoo_results(html, 10).is_empty());
    }

    #[test]
    fn test_parse_yahoo_respects_max_results() {
        let html = r#"<html><body><div id="web">
<div class="algo"><h3><a href="https://example.com/one">First hit</a></h3><p>One</p></div>
<div class="algo"><h3><a href="https://example.com/two">Second hit</a></h3><p>Two</p></div>
<div class="algo"><h3><a href="https://example.com/three">Third hit</a></h3><p>Three</p></div>
<div class="compPagination"><a href="https://search.yahoo.com/search?p=x&amp;b=8">2</a></div>
</div></body></html>"#;

        let limited = core_search::parse_yahoo_results(html, 2);
        assert_eq!(limited.len(), 2);
        assert_eq!(limited[0].title, "First hit");
        assert_eq!(limited[0].snippet, "One");
        assert_eq!(limited[1].title, "Second hit");

        let all = core_search::parse_yahoo_results(html, 10);
        assert_eq!(all.len(), 3);
        assert_eq!(all[2].title, "Third hit");
    }

    #[test]
    fn test_parse_yahoo_zero_max_returns_nothing() {
        let html = r#"<div class="algo"><h3><a href="https://example.com/one">First hit</a></h3><p>One</p></div>"#;
        assert!(core_search::parse_yahoo_results(html, 0).is_empty());
    }
}

mod bing {
    use crate::web_search as core_search;

    #[test]
    fn test_parse_empty_html() {
        let results = core_search::parse_bing_results("<html></html>", 5);
        assert!(results.is_empty());
    }

    #[test]
    fn test_parse_bing_extracts_titles_urls_and_snippets() {
        let html = r#"<html><body><ol id="b_results">
<li class="b_algo">
    <h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=x&amp;u=a1aHR0cHM6Ly93d3cucnVzdC1sYW5nLm9yZy9sZWFybg&amp;ntb=1">Learn Rust</a></h2>
    <p class="b_lineclamp2 b_algoSlug"><span class="algoSlug_icon">Web</span><svg></svg>Learn Rust with example projects.</p>
</li>
<li class="b_algo">
    <h2><a href="https://doc.rust-lang.org/cargo/">Cargo Book</a></h2>
    <div class="b_caption"><p>Cargo is the Rust package manager.</p></div>
</li>
<li class="b_algo">
    <h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=y&amp;u=a1aHR0cHM6Ly9naXRodWIuY29tL3J1c3QvbGVhcm4&amp;ntb=1">GitHub repository</a></h2>
    <p>Community-driven tutorials and translations.</p>
</li>
</ol></body></html>"#;

        let results = core_search::parse_bing_results(html, 10);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].title, "Learn Rust");
        assert_eq!(results[0].url, "https://www.rust-lang.org/learn");
        assert_eq!(results[0].snippet, "Learn Rust with example projects.");
        assert_eq!(results[1].title, "Cargo Book");
        assert_eq!(results[1].url, "https://doc.rust-lang.org/cargo/");
        assert_eq!(results[1].snippet, "Cargo is the Rust package manager.");
        assert_eq!(results[2].title, "GitHub repository");
        assert_eq!(results[2].url, "https://github.com/rust/learn");
        assert_eq!(
            results[2].snippet,
            "Community-driven tutorials and translations."
        );
    }

    #[test]
    fn test_parse_bing_multilingual_results() {
        let html = r#"<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://zh.example.com/rust">Rust 官方网站 - Rust 编程语言</a></h2><p>Rust 是一门着眼于安全性与高性能的系统编程语言。</p></li>
<li class="b_algo"><h2><a href="https://ja.example.com/rust">Rust 公式サイト - Rust プログラミング言語</a></h2><p>Rust は高速でメモリ安全なシステムプログラミング言語です。</p></li>
<li class="b_algo"><h2><a href="https://ko.example.com/rust">Rust 공식 사이트 - Rust 프로그래밍 언어</a></h2><p>Rust는 빠르고 메모리 안전한 시스템 프로그래밍 언어입니다.</p></li>
</ol></body></html>"#;

        let results = core_search::parse_bing_results(html, 10);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].title, "Rust 官方网站 - Rust 编程语言");
        assert_eq!(
            results[1].title,
            "Rust 公式サイト - Rust プログラミング言語"
        );
        assert_eq!(results[2].title, "Rust 공식 사이트 - Rust 프로그래밍 언어");
    }
}
