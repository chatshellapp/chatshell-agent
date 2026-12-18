//! The environment section of a turn's system prompt (core
//! `environment_prompt`), shared with desktop.

use chatshell_agent_core::environment_prompt::{self as core_env, Environment};

/// `system_prompt` with the environment section appended: the model that
/// answers (`provider_type`/`model_id`), `platform` (`ios`, `android`) and
/// today's date.
#[uniffi::export]
pub fn system_prompt_with_environment(
    system_prompt: Option<String>,
    provider_type: String,
    model_id: String,
    platform: String,
) -> String {
    let today = core_env::today_label();
    core_env::with_environment(
        system_prompt.as_deref(),
        &Environment {
            provider_type: &provider_type,
            model_id: &model_id,
            platform: &platform,
            today: &today,
            working_dir: None,
            shell: None,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_the_section() {
        let prompt = system_prompt_with_environment(
            Some("Be brief.".into()),
            "openai".into(),
            "gpt-x".into(),
            "ios".into(),
        );
        assert!(prompt.starts_with("Be brief.\n\nYou are running on model openai/gpt-x"));
        assert!(prompt.contains("- Platform: ios\n- Today's date: "));
    }
}
