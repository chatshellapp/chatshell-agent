//! Print the warning harness report (see `chatshell_agent_core::warn_harness`).
//!
//! ```text
//! cargo run -p chatshell-agent-core --example warn_harness [corpus.txt]
//! ```
//!
//! Without an argument the bundled corpus is used.

use chatshell_agent_core::warn_harness;

fn main() -> anyhow::Result<()> {
    let text = match std::env::args().nth(1) {
        Some(path) => std::fs::read_to_string(path)?,
        None => warn_harness::BUNDLED_CORPUS.to_string(),
    };
    let workspace = tempfile::tempdir()?;
    let report = warn_harness::measure(&warn_harness::parse_corpus(&text), workspace.path());
    print!("{}", report.render());
    Ok(())
}
