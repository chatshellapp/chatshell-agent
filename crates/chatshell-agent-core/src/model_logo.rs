//! Brand icons for models, shared by every app.
//!
//! [`MODEL_LOGO_RULES`] maps a model id (or, failing that, its display
//! name) to the icon every app bundles under the same file name: desktop
//! in `src/assets/avatars/models/`, iOS in `Resources/Avatars/models/`,
//! Android in `assets/avatars/`. iOS and Android call [`model_logo`]
//! through the FFI; desktop resolves in the renderer from the same table,
//! exported to TypeScript by `cargo test` in its `src-tauri`, and checks
//! itself against [`MODEL_LOGO_CASES`].
//!
//! Rules are case-insensitive regular expressions tried in order; the first
//! match wins. Families built on other models (Nemotron, DeepSeek distills,
//! Hermes, Dolphin) come before their bases, and a vendor's own path prefix
//! is the last resort. Patterns stay within the syntax JavaScript, ICU and
//! Rust share: no look-around, no backreferences.

use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};

/// One rule: models whose id or name matches `pattern` show `logo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLogoRule {
    pub pattern: &'static str,
    pub logo: &'static str,
}

const fn rule(pattern: &'static str, logo: &'static str) -> ModelLogoRule {
    ModelLogoRule { pattern, logo }
}

/// Every rule, in match order.
pub static MODEL_LOGO_RULES: &[ModelLogoRule] = &[
    // OpenAI
    rule(
        r#"((^|[/:\s-])o[1-9]\b|gpt|text-moderation|text-embedding-(3|ada)|dall-e|whisper|(^|/)tts-1|(^|[/-])codex|(^|/)sora-)"#,
        "gpt",
    ),
    // Anthropic
    rule(r#"(claude|anthropic)"#, "claude"),
    // Google
    rule(
        r#"(gemini|nano-banana|(^|[/-])palm-?2|chat-bison|text-bison|bison-)"#,
        "gemini",
    ),
    rule(
        r#"(^|[/.])(veo|imagen|lyria)($|[-0-9.])|(^|/)deep-research"#,
        "model-google",
    ),
    rule(r#"gemma"#, "gemma"),
    // Families built on other bases, ahead of those bases
    rule(r#"(nemotron|nemoretriever|(^|/)nv-embed)"#, "model-nvidia"),
    rule(r#"deepseek"#, "model-deepseek"),
    rule(r#"(hermes|nousresearch)"#, "nous"),
    rule(r#"dolphin"#, "dolphin"),
    // Meta
    rule(r#"llama"#, "llama"),
    // Meta's Muse family; ahead of iFlytek's Spark
    rule(r#"(^|[/:\s])muse[-\s]"#, "muse"),
    // Alibaba (Qwen, Tongyi, Wan)
    rule(r#"(qwen|qwq|qvq|tongyi|(^|/)wan(x|[-0-9.]))"#, "qwen"),
    // Zhipu / Z.ai; ahead of Mistral, which also hosts GLM
    rule(r#"(glm|chatglm|cogview|zhipu)"#, "glm"),
    rule(
        r#"(mixtral|mistral|codestral|ministral|magistral|devstral|pixtral|voxtral)"#,
        "model-mistral",
    ),
    rule(r#"(moonshot|kimi)"#, "kimi"),
    // ByteDance (Doubao, Seed, Dola)
    rule(
        r#"(doubao|seedream|seedance|(^|/)(seed|dola)-|ep-202)"#,
        "doubao",
    ),
    rule(r#"(ernie|wenxin|tao-)"#, "wenxin"),
    rule(r#"(hunyuan|\bhy([0-9]|-mt))"#, "hunyuan"),
    rule(r#"(sparkdesk|generalv|(^|[/\s])spark)"#, "spark"),
    rule(r#"(^|[/\s])yi-"#, "model-yi"),
    rule(
        r#"(cohere|command-r|command-a|(^|[/-])aya-)"#,
        "model-cohere",
    ),
    rule(r#"(step-|stepaudio)"#, "model-stepfun"),
    rule(r#"(minimax|abab)"#, "model-minimax"),
    rule(r#"(stable-|sdxl|sd3|sd2)"#, "stability"),
    rule(r#"grok"#, "grok"),
    rule(r#"(phi-|wizardlm|microsoft|(^|/)mai-)"#, "microsoft"),
    rule(r#"baichuan"#, "model-baichuan"),
    rule(r#"(copilot|^(creative|balanced|precise)$)"#, "copilot"),
    rule(r#"(sonar|perplexity)"#, "model-perplexity"),
    rule(r#"groq/"#, "model-groq"),
    rule(r#"mimo"#, "model-mimo"),
    rule(r#"jamba"#, "jamba"),
    rule(r#"(internlm|internvl)"#, "internlm"),
    rule(r#"flux"#, "flux"),
    rule(r#"dbrx"#, "dbrx"),
    rule(r#"hailuo"#, "hailuo"),
    rule(r#"(midjourney|mj-)"#, "midjourney"),
    rule(r#"codegeex"#, "codegeex"),
    rule(r#"rwkv"#, "rwkv"),
    rule(r#"(solar|upstage)"#, "upstage"),
    rule(r#"voyage-"#, "voyage"),
    rule(r#"(^|[/.])nova-"#, "nova"),
    rule(r#"titan-(embed|text|image)"#, "aws"),
    rule(r#"((^|/)(ling|ring)-|inclusionai)"#, "ling"),
    rule(r#"longcat"#, "longcat"),
    rule(r#"(^|/)kling"#, "kling"),
    rule(r#"(^|/)mercury-"#, "inception"),
    rule(r#"((^|/)granite-|ibm-granite)"#, "ibm"),
    rule(r#"((^|/)lfm-?[0-9]|liquidai)"#, "liquid"),
    rule(r#"recraft"#, "recraft"),
    rule(r#"ideogram"#, "ideogram"),
    rule(r#"((^|/)fugu-|sakana)"#, "sakana"),
    rule(r#"((^|/)laguna-|poolside)"#, "poolside"),
    rule(r#"((^|/)trinity-|arcee)"#, "arcee"),
    rule(r#"((^|/)bge-|(^|/)baai/)"#, "baai"),
    rule(r#"(^|/)morph-"#, "morph"),
    rule(r#"(^|/)aion-"#, "aionlabs"),
    rule(r#"((^|/)reka-|rekaai)"#, "reka"),
    rule(r#"(inkling|thinkingmachines)"#, "thinkingmachines"),
    // Last resort: the vendor's own prefix, for models outside the families above
    rule(r#"(^|/)nvidia/"#, "model-nvidia"),
    rule(r#"(^|/)voyage/"#, "voyage"),
    rule(r#"(^|/)openai/"#, "gpt"),
    rule(r#"(^|/)(meta|meta-llama|facebook)/"#, "llama"),
    rule(r#"(^|/)google/"#, "model-google"),
    rule(r#"(^|/)(alibaba|qwen)/"#, "qwen"),
    rule(r#"(^|/)tencent/"#, "hunyuan"),
    rule(r#"(^|/)bytedance(-seed)?/"#, "doubao"),
    rule(r#"(^|/)baidu/"#, "wenxin"),
    rule(r#"(^|/)stepfun(-ai)?/"#, "model-stepfun"),
    rule(r#"(^|/)mistralai/"#, "model-mistral"),
    rule(r#"(^|/)(amazon|aws)[/.]"#, "aws"),
];

static COMPILED: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    MODEL_LOGO_RULES
        .iter()
        .map(|rule| {
            let regex = RegexBuilder::new(rule.pattern)
                .case_insensitive(true)
                .build()
                .unwrap_or_else(|error| panic!("model logo pattern {}: {error}", rule.pattern));
            (regex, rule.logo)
        })
        .collect()
});

fn logo_for(text: &str) -> Option<&'static str> {
    if text.is_empty() {
        return None;
    }
    COMPILED
        .iter()
        .find(|(regex, _)| regex.is_match(text))
        .map(|(_, logo)| *logo)
}

/// The icon for a model: by its id first, then by its display name, so a
/// row whose id carries no known mark still gets the one its name spells
/// out. `None` shows a letter.
pub fn model_logo(model_id: &str, name: Option<&str>) -> Option<&'static str> {
    logo_for(model_id).or_else(|| name.and_then(logo_for))
}

/// Every icon name the rules use, sorted, so apps can check they bundle
/// each one.
pub fn model_logo_names() -> Vec<&'static str> {
    let mut names: Vec<_> = MODEL_LOGO_RULES.iter().map(|rule| rule.logo).collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Model ids and the icon each must get (`None`: no icon). The core tests
/// run them, and desktop runs them against its renderer-side matcher.
#[doc(hidden)]
pub static MODEL_LOGO_CASES: &[(&str, Option<&str>)] = &[
    (
        "nvidia/llama-3.3-nemotron-super-49b-v1.5",
        Some("model-nvidia"),
    ),
    ("deepseek-r1-distill-qwen-32b", Some("model-deepseek")),
    ("deepseek-r1-distill-llama-70b", Some("model-deepseek")),
    ("nousresearch/hermes-3-llama-3.1-405b", Some("nous")),
    (
        "cognitivecomputations/dolphin-mistral-24b-venice-edition",
        Some("dolphin"),
    ),
    ("mistral/glm-5.3", Some("glm")),
    ("tongyi-intent-detect-v3", Some("qwen")),
    ("writer/palmyra-x5", None),
    ("kilo-auto/balanced", None),
    ("palm-2", Some("gemini")),
    ("creative", Some("copilot")),
    ("yi-large", Some("model-yi")),
    ("devstral-2512", Some("model-mistral")),
    ("voxtral-small-2507", Some("model-mistral")),
    ("command-a-03-2025", Some("model-cohere")),
    ("c4ai-aya-expanse-32b", Some("model-cohere")),
    ("tencent/hy-mt2-7b", Some("hunyuan")),
    ("google/veo3.1", Some("model-google")),
    ("google/imagen-4", Some("model-google")),
    ("nano-banana-pro", Some("gemini")),
    ("bytedance/dola-seed-2.0-pro", Some("doubao")),
    ("wan2.7-image", Some("qwen")),
    ("codex-mini", Some("gpt")),
    ("openai/sora-2", Some("gpt")),
    ("stepaudio-2.5-tts", Some("model-stepfun")),
    ("nvidia/cosmos-reason2-8b", Some("model-nvidia")),
    ("voyage/rerank-2.5", Some("voyage")),
    ("meta/esmfold", Some("llama")),
    ("amazon.nova-pro-v1:0", Some("nova")),
    ("amazon/titan-embed-text-v2", Some("aws")),
    ("inclusionai/ling-3.0-flash", Some("ling")),
    ("Ring-1T", Some("ling")),
    ("meituan/longcat-2.0", Some("longcat")),
    ("klingai/kling-v2.6-t2v", Some("kling")),
    ("thinkingmachines/inkling-small", Some("thinkingmachines")),
    ("inception/mercury-2", Some("inception")),
    ("ibm-granite/granite-4.2-8b", Some("ibm")),
    ("liquid/lfm-2.5-2.6b", Some("liquid")),
    ("recraft/recraft-v4", Some("recraft")),
    ("ideogramai/ideogram-v2a", Some("ideogram")),
    ("sakana/fugu-ultra", Some("sakana")),
    ("poolside/laguna-s-2.1", Some("poolside")),
    ("arcee-ai/trinity-large-thinking", Some("arcee")),
    ("baai/bge-m3", Some("baai")),
    ("morph/morph-v3-fast", Some("morph")),
    ("aion-labs/aion-3.5", Some("aionlabs")),
    ("rekaai/reka-flash-3", Some("reka")),
    ("holo3-35b-a3b", None),
    ("Sao10K/L3.1-70B-Euryale-v2.2", None),
    ("vispark/vision-large", None),
    ("x-ai/grok-voice-tts-1.0", Some("grok")),
    ("gemini-2.5-pro-tts", Some("gemini")),
    ("mimo-v2.5-tts", Some("model-mimo")),
    ("qwen3-tts-voicedesign", Some("qwen")),
    ("solar-pro3", Some("upstage")),
    ("o3-mini", Some("gpt")),
    ("openai-o3", Some("gpt")),
    ("tts-1-hd", Some("gpt")),
    ("gpt-4o-mini-tts", Some("gpt")),
    ("spark-x1", Some("spark")),
    ("generalv3.5", Some("spark")),
    ("mai-code-1.1-flash", Some("microsoft")),
    ("seed-2-1-turbo", Some("doubao")),
    ("muse-spark-1.3", Some("muse")),
    ("meta/muse-glimmer-1.5", Some("muse")),
    ("meta/muse-ember-1.1", Some("muse")),
    ("Meta: Muse Wonder", Some("muse")),
    ("meta-llama/llama-4-scout", Some("llama")),
    ("museum-7b", None),
    ("totally-unknown-model", None),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rule_compiles() {
        assert_eq!(COMPILED.len(), MODEL_LOGO_RULES.len());
    }

    #[test]
    fn patterns_are_unique() {
        let mut patterns: Vec<_> = MODEL_LOGO_RULES.iter().map(|rule| rule.pattern).collect();
        patterns.sort_unstable();
        let count = patterns.len();
        patterns.dedup();
        assert_eq!(patterns.len(), count);
    }

    #[test]
    fn cases_resolve() {
        for (id, expected) in MODEL_LOGO_CASES {
            assert_eq!(model_logo(id, None), *expected, "{id}");
        }
    }

    #[test]
    fn the_name_is_the_fallback() {
        assert_eq!(
            model_logo("internal-alias-7", Some("Claude 3.5 Sonnet")),
            Some("claude")
        );
        assert_eq!(model_logo("gpt-4o", Some("Claude")), Some("gpt"));
        assert_eq!(model_logo("internal-alias-7", Some("House Model")), None);
        assert_eq!(model_logo("", None), None);
    }

    #[test]
    fn names_cover_every_rule() {
        let names = model_logo_names();
        for rule in MODEL_LOGO_RULES {
            assert!(names.contains(&rule.logo));
        }
    }
}
