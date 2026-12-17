//! Write the compact capability table the apps bundle.
//!
//! ```sh
//! curl -sSfL https://models.dev/api.json -o /tmp/api.json
//! cargo run -p chatshell-agent-core --example compact_capabilities -- /tmp/api.json model-capabilities.json
//! ```
//!
//! Copy the output to each app's bundled `model-capabilities.json`
//! (desktop `src-tauri/resources/`, iOS `Sources/ChatShellCore/Resources/`,
//! Android `app/src/main/assets/`).

use chatshell_agent_core::model_capabilities::CapabilitySnapshot;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        anyhow::bail!("usage: compact_capabilities <models.dev api.json> <output.json>");
    };
    let snapshot = CapabilitySnapshot::parse(&std::fs::read(&input)?)?;
    std::fs::write(&output, snapshot.to_compact())?;
    println!(
        "{} models, version {}",
        snapshot.model_count(),
        snapshot.version.as_deref().unwrap_or("unknown")
    );
    Ok(())
}
