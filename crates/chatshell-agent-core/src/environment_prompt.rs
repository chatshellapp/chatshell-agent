//! The environment section of a chat turn's system prompt, for every host
//! (moved from desktop's `commands/chat/streaming.rs`): which model is
//! answering, the platform, today's date, and on desktop the shell and the
//! working directory; plus where files go when the turn can write them.

/// The platform name the prompt uses for a Rust `std::env::consts::OS`
/// value: `macos` reads as `darwin`; the rest as they are (`ios`,
/// `android`, `linux`, `windows`).
pub fn platform_label(os: &str) -> &str {
    match os {
        "macos" => "darwin",
        other => other,
    }
}

/// Today's date as the prompt writes it ("Mon Oct 20 2026"), local time.
pub fn today_label() -> String {
    chrono::Local::now().format("%a %b %d %Y").to_string()
}

/// What the environment section describes.
#[derive(Debug, Clone, Default)]
pub struct Environment<'a> {
    pub provider_type: &'a str,
    pub model_id: &'a str,
    /// See [`platform_label`].
    pub platform: &'a str,
    /// See [`today_label`].
    pub today: &'a str,
    /// The conversation's working directory (desktop).
    pub working_dir: Option<&'a str>,
    /// The shell commands run in (`bash 5.2.37 — /bin/bash — sandboxed`),
    /// when the bash tool is on.
    pub shell: Option<&'a str>,
}

/// The environment section, starting with a blank line so it appends to a
/// system prompt.
pub fn environment_block(env: &Environment<'_>) -> String {
    let mut block = format!(
        "\n\nYou are running on model {}/{}\n\n## Environment\n\n- Platform: {}\n- Today's date: {}",
        env.provider_type, env.model_id, env.platform, env.today,
    );
    if let Some(shell) = env.shell {
        block.push_str(&format!("\n- Shell: {shell}"));
    }
    if let Some(working_dir) = env.working_dir {
        let is_git_repo = std::path::Path::new(working_dir).join(".git").exists();
        block.push_str(&format!(
            "\n- Working directory: {working_dir}\n- Is directory a git repo: {}",
            if is_git_repo { "yes" } else { "no" },
        ));
    }
    block
}

/// `system_prompt` with the environment section appended (a turn with no
/// system prompt gets the section alone).
pub fn with_environment(system_prompt: Option<&str>, env: &Environment<'_>) -> String {
    let block = environment_block(env);
    match system_prompt.map(str::trim_end).filter(|p| !p.is_empty()) {
        Some(prompt) => format!("{prompt}{block}"),
        None => block.trim_start().to_string(),
    }
}

/// Where files go, for a turn that can write files (`can_write`) or run
/// commands (`has_bash`): deliverables in the working directory (or ask
/// for a place), scratch in `$TMPDIR`. `None` when it can do neither.
pub fn file_placement_instructions(
    working_dir: Option<&str>,
    can_write: bool,
    has_bash: bool,
) -> Option<String> {
    if !can_write && !has_bash {
        return None;
    }
    let scratch = if has_bash {
        "Keep scratch and intermediate files (downloads, temporary scripts, \
         partial results) in $TMPDIR, not next to the user's files."
    } else {
        "Do not leave scratch or intermediate files behind."
    };
    let deliverables = match working_dir {
        Some(dir) => format!(
            "Save files the user asked for (deliverables) in the working directory \
             ({dir}), at the location they named, or in an outputs/ folder there when \
             they named none. Mention each saved file's path in your reply."
        ),
        None => "This conversation has no working directory. Before saving a \
                 deliverable, ask the user where it should go (or suggest setting a \
                 working directory) unless they already gave a path; mention each \
                 saved file's path in your reply."
            .to_string(),
    };
    Some(format!("## Files\n\n- {deliverables}\n- {scratch}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(platform: &'a str) -> Environment<'a> {
        Environment {
            provider_type: "anthropic",
            model_id: "claude-4",
            platform,
            today: "Mon Oct 20 2026",
            working_dir: None,
            shell: None,
        }
    }

    #[test]
    fn platform_labels() {
        assert_eq!(platform_label("macos"), "darwin");
        assert_eq!(platform_label("linux"), "linux");
        assert_eq!(platform_label("ios"), "ios");
    }

    #[test]
    fn formats_model_platform_and_date() {
        let block = environment_block(&env("darwin"));
        assert_eq!(
            block,
            "\n\nYou are running on model anthropic/claude-4\n\n## Environment\n\n- Platform: darwin\n- Today's date: Mon Oct 20 2026"
        );
        assert!(!block.contains("Working directory"));
    }

    #[test]
    fn names_the_windows_shell() {
        let block = environment_block(&Environment {
            shell: Some("PowerShell 7.4.6"),
            ..env("windows")
        });
        assert!(
            block.ends_with(
                "- Platform: windows\n- Today's date: Mon Oct 20 2026\n- Shell: PowerShell 7.4.6"
            ),
            "{block}"
        );
    }

    #[test]
    fn reports_git_repo_status_of_working_dir() {
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().join("plain");
        std::fs::create_dir_all(&plain).unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();

        let with_repo = environment_block(&Environment {
            working_dir: repo.to_str(),
            ..env("linux")
        });
        assert!(with_repo.contains(&format!("\n- Working directory: {}", repo.display())));
        assert!(with_repo.contains("- Is directory a git repo: yes"));

        let without_repo = environment_block(&Environment {
            working_dir: plain.to_str(),
            ..env("linux")
        });
        assert!(without_repo.contains("- Is directory a git repo: no"));
    }

    #[test]
    fn appends_to_a_prompt_or_stands_alone() {
        assert_eq!(
            with_environment(Some("Be brief.\n"), &env("ios")),
            format!("Be brief.{}", environment_block(&env("ios")))
        );
        let alone = with_environment(None, &env("android"));
        assert!(alone.starts_with("You are running on model anthropic/claude-4"));
        assert_eq!(with_environment(Some("  "), &env("android")), alone);
    }

    #[test]
    fn file_placement_separates_deliverables_from_scratch() {
        assert!(file_placement_instructions(Some("/w"), false, false).is_none());
        let with_dir = file_placement_instructions(Some("/w"), true, true).unwrap();
        assert!(with_dir.contains("working directory (/w)"), "{with_dir}");
        assert!(with_dir.contains("outputs/"), "{with_dir}");
        assert!(with_dir.contains("$TMPDIR"), "{with_dir}");
        let without_dir = file_placement_instructions(None, true, false).unwrap();
        assert!(without_dir.contains("ask the user where"), "{without_dir}");
        assert!(!without_dir.contains("$TMPDIR"), "{without_dir}");
    }

    #[test]
    fn today_label_shape() {
        let today = today_label();
        assert_eq!(today.split(' ').count(), 4, "{today}");
    }
}
