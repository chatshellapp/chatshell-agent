//! The process of one assistant turn (thinking, tool calls, and the text
//! between them) as the chat transcript shows it: the step grouping, the
//! fold/answer split, step statuses and labels, the group summary, the
//! header state, and the small formatting rules around them.
//!
//! Port of desktop `lib/process-group.ts`, `lib/step-grouping.ts`, and
//! `segmentSteps` (ProcessGroup.tsx). iOS and Android call this through
//! FFI so a turn folds, labels, and summarizes the same way on every
//! platform. Everything here is pure and language-neutral: hosts map
//! the results to their own localized copy and icons, and refer back to
//! their tool-call rows by id.

use crate::thinking::parse_thinking_content;

// MARK: - Tool names, labels, statuses

/// A tool call's name as the process shows it. Desktop stores a server tool
/// as `mcp__<server>__<tool>`; iOS and Android store the `mcp_tool_use`
/// meta-tool with the server and tool in its input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolName {
    pub tool_name: String,
    pub server_name: Option<String>,
}

/// Splits `mcp__<server>__<tool>`; any other name is a plain tool name.
pub fn parse_tool_name(raw: &str) -> ParsedToolName {
    if let Some(rest) = raw.strip_prefix("mcp__")
        && let Some((server, tool)) = rest.split_once("__")
        && !server.is_empty()
        && !tool.is_empty()
    {
        return ParsedToolName {
            tool_name: tool.to_string(),
            server_name: Some(server.to_string()),
        };
    }
    ParsedToolName {
        tool_name: raw.to_string(),
        server_name: None,
    }
}

/// The stored and displayed name of server `server`'s tool `tool`:
/// `mcp__<server>__<tool>`, the form [`parse_tool_name`] splits.
pub fn mcp_tool_name(server: &str, tool: &str) -> String {
    format!("mcp__{}__{}", sanitize_server_name(server), tool)
}

/// Build a display-friendly tool name: prefix MCP tools with `mcp__{server_name}__`.
/// Built-in tools are returned as-is.
pub fn mcp_display_name(
    original_name: &str,
    server_name_map: &std::collections::HashMap<String, String>,
) -> String {
    match server_name_map.get(original_name) {
        Some(server_name) => mcp_tool_name(server_name, original_name),
        None => original_name.to_string(),
    }
}

/// Build display name from a stored tool key (composite "server/tool" in lazy-load, or plain name).
pub fn mcp_display_name_from_stored(
    stored_key: &str,
    server_name_map: &std::collections::HashMap<String, String>,
) -> String {
    if let Some((server, tool)) = stored_key.split_once('/') {
        mcp_tool_name(server, tool)
    } else {
        mcp_display_name(stored_key, server_name_map)
    }
}

/// Sanitize an MCP server name for use in the `mcp__<name>__` prefix.
/// Keeps alphanumeric chars and hyphens; replaces everything else with hyphens.
pub fn sanitize_server_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    s.trim_matches('-').to_string()
}

/// The server a tool call talks to, as the key servers are matched by
/// ([`sanitize_server_name`]): a server tool's `mcp__<server>__<tool>`, or
/// the `server` argument of `mcp_schema`, `mcp_tool_use` and
/// `mcp_resource_read`. `None` for other tools, or while a meta-tool's
/// input does not yet name its server.
pub fn mcp_call_server_key(raw_name: &str, input_json: Option<&str>) -> Option<String> {
    let parsed = parse_tool_name(raw_name);
    let server = match parsed.server_name {
        Some(server) => server,
        None => {
            if !matches!(
                parsed.tool_name.as_str(),
                "mcp_schema" | "mcp_tool_use" | "mcp_resource_read"
            ) {
                return None;
            }
            let input: serde_json::Value = serde_json::from_str(input_json?).ok()?;
            input.get("server")?.as_str()?.to_string()
        }
    };
    let key = sanitize_server_name(&server);
    (!key.is_empty()).then_some(key)
}

/// Resolve an incoming tool call into its (actual tool name, display name,
/// display input), unpacking the `mcp_tool_use` meta-tool envelope.
/// The actual name is the composite `server/tool` key used for auth lookup.
pub fn resolve_tool_display(
    tool_name: &str,
    tool_input: &str,
    server_name_map: &std::collections::HashMap<String, String>,
) -> (String, String, String) {
    if tool_name == "mcp_tool_use" {
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(tool_input) {
            let server_name = parsed["server"].as_str().unwrap_or("unknown").to_string();
            let real_name = parsed["tool"]
                .as_str()
                .unwrap_or("mcp_tool_use")
                .to_string();
            let inner_args = parsed
                .get("arguments")
                .map(|a| a.to_string())
                .unwrap_or_else(|| "{}".to_string());
            // Store composite key for auth lookup; build display name directly
            let composite_key = format!("{}/{}", server_name, real_name);
            let display = mcp_tool_name(&server_name, &real_name);
            (composite_key, display, inner_args)
        } else {
            let fallback_name = tool_name.to_string();
            let display = mcp_display_name(&fallback_name, server_name_map);
            (fallback_name, display, tool_input.to_string())
        }
    } else {
        let name = tool_name.to_string();
        let display = mcp_display_name(&name, server_name_map);
        (name, display, tool_input.to_string())
    }
}

/// Label family of a tool: each has a running and a done form, and an icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToolLabelKind {
    WebSearch,
    WebFetch,
    Bash,
    KillShell,
    Read,
    Write,
    Edit,
    Glob,
    Grep,
    Mcp,
    McpSchema,
    McpResource,
    AskUser,
    Skill,
    Generic,
}

/// Label family for a stored tool name; MCP server tools share one label.
pub fn tool_label_kind(raw_name: &str) -> ToolLabelKind {
    let parsed = parse_tool_name(raw_name);
    if parsed.server_name.is_some() {
        return ToolLabelKind::Mcp;
    }
    match parsed.tool_name.as_str() {
        "web_search" => ToolLabelKind::WebSearch,
        "web_fetch" => ToolLabelKind::WebFetch,
        "bash" => ToolLabelKind::Bash,
        "kill_shell" => ToolLabelKind::KillShell,
        "read" => ToolLabelKind::Read,
        "write" => ToolLabelKind::Write,
        "edit" => ToolLabelKind::Edit,
        "glob" => ToolLabelKind::Glob,
        "grep" => ToolLabelKind::Grep,
        "ask_user" => ToolLabelKind::AskUser,
        "skill" => ToolLabelKind::Skill,
        // MCP meta-tools: call a server tool, look up a tool's schema, read
        // a server resource.
        "mcp_tool_use" => ToolLabelKind::Mcp,
        "mcp_schema" => ToolLabelKind::McpSchema,
        "mcp_resource_read" => ToolLabelKind::McpResource,
        _ => ToolLabelKind::Generic,
    }
}

/// Status of one process step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Canceled,
    Skipped,
    Blocked,
}

impl StepStatus {
    /// Pending and running steps are still at work.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Pending | Self::Running)
    }
}

/// Step status of a tool call. The stored status (`success`, `error`,
/// `cancelled`, `running`, `pending`, `skipped`) maps to the shared
/// vocabulary; `blocked_by_review` (an auto-review denial or failure that
/// was not overridden) wins, because the tool did not run.
pub fn tool_step_status(raw_status: Option<&str>, blocked_by_review: bool) -> StepStatus {
    if blocked_by_review {
        return StepStatus::Blocked;
    }
    match raw_status.map(str::to_ascii_lowercase).as_deref() {
        Some("pending") => StepStatus::Pending,
        Some("running") => StepStatus::Running,
        Some("error") => StepStatus::Failed,
        Some("cancelled") => StepStatus::Canceled,
        Some("skipped") => StepStatus::Skipped,
        _ => StepStatus::Completed,
    }
}

/// A call of a finished run still marked pending or running was cut off
/// with the run: it reads as canceled rather than running forever.
pub fn settled_status(status: StepStatus, live: bool) -> StepStatus {
    if !live && status.is_active() {
        StepStatus::Canceled
    } else {
        status
    }
}

// MARK: - Steps

/// A stored text step: a thinking segment or a content block, with its
/// place in the turn's shared `display_order`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextStep {
    pub id: String,
    pub content: String,
    pub order: i64,
}

/// A tool call's id and its place in the shared order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolStep {
    pub id: String,
    pub order: i64,
}

/// One item of a turn's process, in stream order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessItem {
    Thinking {
        id: String,
        content: String,
        active: bool,
    },
    /// A tool call; `thinking` is the thinking that led to it, shown as its
    /// own entry before the call.
    Tool {
        id: String,
        thinking: Option<String>,
    },
    /// Text the model wrote before or between tool calls.
    Content { id: String, content: String },
}

impl ProcessItem {
    pub fn id(&self) -> &str {
        match self {
            Self::Thinking { id, .. } | Self::Tool { id, .. } | Self::Content { id, .. } => id,
        }
    }

    fn is_tool(&self) -> bool {
        matches!(self, Self::Tool { .. })
    }

    fn is_content(&self) -> bool {
        matches!(self, Self::Content { .. })
    }
}

/// A stored step before grouping (desktop `ProcessStep`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderedStep {
    Thinking {
        id: String,
        content: String,
        active: bool,
    },
    Tool {
        id: String,
    },
    Content {
        id: String,
        content: String,
    },
}

/// Groups ordered steps for display (desktop `groupOrderedSteps`): merges
/// consecutive thinking into one block, attaches a finished thinking block
/// to the tool call that follows it, and passes content through.
pub fn group_ordered_steps(steps: Vec<OrderedStep>) -> Vec<ProcessItem> {
    let mut items = Vec::new();
    let mut pending: Option<(String, String, bool)> = None;
    let flush = |pending: &mut Option<(String, String, bool)>, items: &mut Vec<ProcessItem>| {
        if let Some((id, content, active)) = pending.take() {
            items.push(ProcessItem::Thinking {
                id,
                content,
                active,
            });
        }
    };
    for step in steps {
        match step {
            OrderedStep::Thinking {
                id,
                content,
                active,
            } => {
                pending = Some(match pending.take() {
                    Some((first_id, previous, _)) => {
                        (first_id, format!("{previous}\n\n{content}"), active)
                    }
                    None => (id, content, active),
                });
            }
            OrderedStep::Tool { id } => {
                // Streaming thinking stays its own (active) step; the call
                // takes it once it is done.
                if pending.as_ref().is_some_and(|(_, _, active)| *active) {
                    flush(&mut pending, &mut items);
                }
                let thinking = pending.take().map(|(_, content, _)| content);
                items.push(ProcessItem::Tool { id, thinking });
            }
            OrderedStep::Content { id, content } => {
                flush(&mut pending, &mut items);
                items.push(ProcessItem::Content { id, content });
            }
        }
    }
    flush(&mut pending, &mut items);
    items
}

/// A run split into the fold (process) and what follows it (the answer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSplit {
    pub fold: Vec<ProcessItem>,
    pub after: Vec<ProcessItem>,
}

/// Splits a run (desktop `splitRunItems`): the fold holds everything up to
/// the last tool call plus thinking right after it; from the first content
/// after the last tool call on is the answer. Without tool calls the
/// thinking before the first answer text is the process.
pub fn split_run(mut items: Vec<ProcessItem>) -> RunSplit {
    let end = match items.iter().rposition(ProcessItem::is_tool) {
        None => items
            .iter()
            .position(ProcessItem::is_content)
            .unwrap_or(items.len()),
        Some(last_tool) => items[last_tool + 1..]
            .iter()
            .position(ProcessItem::is_content)
            .map_or(items.len(), |first| last_tool + 1 + first),
    };
    let after = items.split_off(end);
    RunSplit { fold: items, after }
}

/// A turn split into its process (the fold) and its answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnProcess {
    /// What the fold holds, in stream order; empty for a plain answer.
    pub steps: Vec<ProcessItem>,
    /// The answer: the text after the process; empty while none was written.
    pub answer: String,
    /// The answer's reasoning is still open in a `<think>` tag (streaming).
    pub answer_thinking_open: bool,
}

/// The stored (or live) rows of one assistant reply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnSource {
    pub message_content: String,
    pub tool_calls: Vec<ToolStep>,
    pub thinking: Vec<TextStep>,
    pub content_blocks: Vec<TextStep>,
    /// The thinking segment streaming right now.
    pub active_thinking_id: Option<String>,
    /// The run is still streaming: an unclosed `<think>` tag is live
    /// reasoning only then.
    pub live: bool,
}

/// Assembles a turn the way desktop `MessageItem` does: thinking, tool
/// calls, and the text between them in `display_order` (thinking first on a
/// tie), thinking merged and attached to the call after it, then split at
/// the answer. Text between tool calls exists only for replies with tool
/// calls (desktop saves content blocks only then); otherwise the message
/// text is the answer. `<think>` tags in text become thinking.
pub fn build_turn(source: &TurnSource) -> TurnProcess {
    // (order, rank, sequence): thinking ranks before tools and text.
    let mut ordered: Vec<(i64, u8, usize, OrderedStep)> = Vec::new();
    let mut push = |order: i64, rank: u8, step: OrderedStep| {
        let seq = ordered.len();
        ordered.push((order, rank, seq, step));
    };
    let has_stored_thinking = source.thinking.iter().any(|t| !t.content.trim().is_empty());
    for step in source
        .thinking
        .iter()
        .filter(|t| !t.content.trim().is_empty())
    {
        push(
            step.order,
            0,
            OrderedStep::Thinking {
                id: step.id.clone(),
                content: step.content.trim().to_string(),
                active: source.active_thinking_id.as_deref() == Some(step.id.as_str()),
            },
        );
    }
    for call in &source.tool_calls {
        push(
            call.order,
            1,
            OrderedStep::Tool {
                id: call.id.clone(),
            },
        );
    }

    let use_blocks = !source.tool_calls.is_empty() && !source.content_blocks.is_empty();
    if use_blocks {
        for block in &source.content_blocks {
            // `<think>` tags inside a block are its own thinking.
            let parsed = parse_thinking_content(&block.content);
            if let Some(thinking) = parsed
                .thinking_content
                .as_deref()
                .filter(|t| !t.trim().is_empty())
            {
                push(
                    block.order,
                    0,
                    OrderedStep::Thinking {
                        id: format!("{}:think", block.id),
                        content: thinking.trim().to_string(),
                        active: source.live && parsed.is_thinking_in_progress,
                    },
                );
            }
            if !parsed.content.trim().is_empty() {
                push(
                    block.order,
                    1,
                    OrderedStep::Content {
                        id: block.id.clone(),
                        content: parsed.content,
                    },
                );
            }
        }
        let run = split_run(group(ordered));
        let answer = run
            .after
            .iter()
            .filter_map(|item| match item {
                ProcessItem::Content { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        return TurnProcess {
            steps: fold_with_trailing_steps(run),
            answer,
            answer_thinking_open: false,
        };
    }

    let parsed = parse_thinking_content(&source.message_content);
    let answer_thinking_open = source.live && parsed.is_thinking_in_progress;
    if let Some(thinking) = parsed
        .thinking_content
        .as_deref()
        .filter(|t| !t.trim().is_empty() && !has_stored_thinking)
    {
        push(
            -1,
            0,
            OrderedStep::Thinking {
                id: "tags".to_string(),
                content: thinking.trim().to_string(),
                active: answer_thinking_open,
            },
        );
    }
    let run = split_run(group(ordered));
    TurnProcess {
        steps: fold_with_trailing_steps(run),
        answer: parsed.content,
        answer_thinking_open,
    }
}

fn group(mut ordered: Vec<(i64, u8, usize, OrderedStep)>) -> Vec<ProcessItem> {
    ordered.sort_by_key(|(order, rank, seq, _)| (*order, *rank, *seq));
    group_ordered_steps(ordered.into_iter().map(|(_, _, _, step)| step).collect())
}

/// Thinking after the answer's first text is still process.
fn fold_with_trailing_steps(run: RunSplit) -> Vec<ProcessItem> {
    let mut steps = run.fold;
    steps.extend(run.after.into_iter().filter(|item| !item.is_content()));
    steps
}

// MARK: - Step lines

/// One entry of a step line: a thinking block or a tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LineEntry {
    Thinking {
        id: String,
        content: String,
        active: bool,
    },
    Tool {
        id: String,
    },
}

impl LineEntry {
    pub fn id(&self) -> &str {
        match self {
            Self::Thinking { id, .. } | Self::Tool { id } => id,
        }
    }
}

/// What the fold shows, in order: body text, or a step line of
/// consecutive tool calls and thinking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessSegment {
    Content {
        id: String,
        content: String,
    },
    /// A step line. Its id is its first tool call's id, stable from the
    /// live run to the saved reply.
    Line {
        id: String,
        entries: Vec<LineEntry>,
    },
}

/// Consecutive tool calls and thinking merge into one step line; the text
/// the model writes between them stays body text (desktop `segmentSteps`).
/// A call's attached thinking becomes its own entry, `<call id>:thinking`.
pub fn segment_steps(steps: &[ProcessItem]) -> Vec<ProcessSegment> {
    let mut segments = Vec::new();
    let mut entries: Vec<LineEntry> = Vec::new();
    let flush = |entries: &mut Vec<LineEntry>, segments: &mut Vec<ProcessSegment>| {
        if entries.is_empty() {
            return;
        }
        let id = entries
            .iter()
            .find(|e| matches!(e, LineEntry::Tool { .. }))
            .unwrap_or(&entries[0])
            .id()
            .to_string();
        segments.push(ProcessSegment::Line {
            id,
            entries: std::mem::take(entries),
        });
    };
    for step in steps {
        match step {
            ProcessItem::Content { id, content } => {
                flush(&mut entries, &mut segments);
                segments.push(ProcessSegment::Content {
                    id: id.clone(),
                    content: content.clone(),
                });
            }
            ProcessItem::Thinking {
                id,
                content,
                active,
            } => entries.push(LineEntry::Thinking {
                id: id.clone(),
                content: content.clone(),
                active: *active,
            }),
            ProcessItem::Tool { id, thinking } => {
                if let Some(thinking) = thinking {
                    entries.push(LineEntry::Thinking {
                        id: format!("{id}:thinking"),
                        content: thinking.clone(),
                        active: false,
                    });
                }
                entries.push(LineEntry::Tool { id: id.clone() });
            }
        }
    }
    flush(&mut entries, &mut segments);
    segments
}

/// What a step line's icon shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineIcon {
    Thinking,
    Tool(ToolLabelKind),
}

/// What a step line's label says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineLabel {
    /// The running tool's running label.
    Running(ToolLabelKind),
    /// A finished tool's done label: a page fetch that just loaded at the
    /// live end of a run, named by its title until the next step starts.
    Done(ToolLabelKind),
    /// "Thinking" while thinking streams.
    Thinking,
    /// "Relevant tools have been used".
    ToolsUsed,
    /// "Thought" for a finished thinking-only line.
    Thought,
}

/// A step line's state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepLineState {
    pub icon: LineIcon,
    pub label: LineLabel,
    /// The label names the running step (and shimmers).
    pub running: bool,
    /// The running entry's id, so a new step restarts the thought ticker.
    pub active_entry_id: Option<String>,
    /// The streaming thought, flattened, while thinking is the running step.
    pub thought: Option<String>,
}

/// A tool entry's label family and status, as a step line reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineToolView {
    pub id: String,
    pub kind: ToolLabelKind,
    pub status: StepStatus,
}

/// The state of a step line: while live, the step running now (the first
/// unfinished tool call, else streaming thinking) names the line; once
/// done, the first tool call's icon and "tools used", or "Thought" for a
/// thinking-only line. `tools` holds each tool entry's kind and status.
///
/// `trailing` marks the run's last segment, where the model's next step
/// appears: there, a page fetch that just finished while nothing runs
/// keeps the line (done label, `active_entry_id` set) so hosts can name
/// the page by its title, known only once it has loaded.
pub fn step_line_state(
    entries: &[LineEntry],
    tools: &[LineToolView],
    live: bool,
    trailing: bool,
) -> StepLineState {
    let tool_view = |id: &str| tools.iter().find(|t| t.id == id);
    let active_index = if live {
        entries
            .iter()
            .position(|e| match e {
                LineEntry::Tool { id } => tool_view(id).is_some_and(|t| t.status.is_active()),
                LineEntry::Thinking { .. } => false,
            })
            .or_else(|| {
                entries
                    .iter()
                    .position(|e| matches!(e, LineEntry::Thinking { active: true, .. }))
            })
    } else {
        None
    };
    let first_tool = entries
        .iter()
        .position(|e| matches!(e, LineEntry::Tool { .. }));
    let icon_of = |entry: Option<&LineEntry>| match entry {
        Some(LineEntry::Tool { id }) => {
            LineIcon::Tool(tool_view(id).map_or(ToolLabelKind::Generic, |t| t.kind))
        }
        _ => LineIcon::Thinking,
    };
    if live && trailing && active_index.is_none() {
        let loaded_page = match entries.last() {
            Some(LineEntry::Tool { id }) => tool_view(id)
                .filter(|t| t.kind == ToolLabelKind::WebFetch && t.status == StepStatus::Completed),
            _ => None,
        };
        if let Some(page) = loaded_page {
            return StepLineState {
                icon: LineIcon::Tool(page.kind),
                label: LineLabel::Done(page.kind),
                running: false,
                active_entry_id: Some(page.id.clone()),
                thought: None,
            };
        }
    }
    match active_index.map(|i| &entries[i]) {
        Some(entry @ LineEntry::Tool { id }) => StepLineState {
            icon: icon_of(Some(entry)),
            label: LineLabel::Running(tool_view(id).map_or(ToolLabelKind::Generic, |t| t.kind)),
            running: true,
            active_entry_id: Some(id.clone()),
            thought: None,
        },
        Some(LineEntry::Thinking { id, content, .. }) => StepLineState {
            icon: LineIcon::Thinking,
            label: LineLabel::Thinking,
            running: true,
            active_entry_id: Some(id.clone()),
            thought: flatten_thought(content),
        },
        None => StepLineState {
            icon: icon_of(entries.get(first_tool.unwrap_or(0))),
            label: if first_tool.is_some() {
                LineLabel::ToolsUsed
            } else {
                LineLabel::Thought
            },
            running: false,
            active_entry_id: None,
            thought: None,
        },
    }
}

// MARK: - Summary and expansion

/// Status of a turn's whole process, from all of its tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GroupStatus {
    Running,
    Completed,
    PartiallyFailed,
    Failed,
    Canceled,
    Blocked,
}

/// How a run ended when it did not complete normally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunOutcome {
    Failed,
    Cancelled,
}

/// What a step line or the turn is doing right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveStep {
    Thinking,
    Tool(ToolLabelKind),
}

/// The summary a process group's header reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupSummary {
    pub status: GroupStatus,
    /// Every requested tool step, including blocked, failed, and canceled.
    pub tool_count: u32,
    pub has_thinking: bool,
    /// What the collapsed header shows while the group runs.
    pub active: Option<ActiveStep>,
}

/// Summarizes a process group (desktop `summarizeProcessGroup`).
/// `tools` are the group's tool calls in order, each with its label family
/// and (settled) status; `thinking_blocks` counts thinking blocks,
/// including thinking attached to calls.
pub fn summarize(
    live: bool,
    outcome: Option<RunOutcome>,
    thinking_blocks: u32,
    thinking_active: bool,
    tools: &[(ToolLabelKind, StepStatus)],
) -> GroupSummary {
    let count = |status: StepStatus| tools.iter().filter(|(_, s)| *s == status).count();
    let failed = count(StepStatus::Failed);
    let blocked = count(StepStatus::Blocked);
    let completed = count(StepStatus::Completed);
    let total = tools.len();
    let status = if live {
        GroupStatus::Running
    } else if outcome == Some(RunOutcome::Failed) {
        GroupStatus::Failed
    } else if outcome == Some(RunOutcome::Cancelled) {
        GroupStatus::Canceled
    } else if total > 0 && blocked == total {
        GroupStatus::Blocked
    } else if failed + blocked > 0 && completed > 0 {
        GroupStatus::PartiallyFailed
    } else if total > 0 && failed + blocked == total {
        GroupStatus::Failed
    } else if tools.iter().any(|(_, s)| *s == StepStatus::Canceled) {
        GroupStatus::Canceled
    } else {
        GroupStatus::Completed
    };
    // Tools execute one after another: the first unfinished call is the
    // one running now.
    let active = if live {
        tools
            .iter()
            .find(|(_, s)| s.is_active())
            .map(|(kind, _)| ActiveStep::Tool(*kind))
            .or(thinking_active.then_some(ActiveStep::Thinking))
    } else {
        None
    };
    GroupSummary {
        status,
        tool_count: total as u32,
        has_thinking: thinking_blocks > 0,
        active,
    }
}

/// Default expansion: open while running, so text written between tool
/// calls stays where it appeared; folded once complete with an answer; open
/// when the process is the only result. A failed or blocked call does not
/// keep it open: the agent works around it and says so in its answer. A
/// manual toggle wins and is applied by the caller.
pub fn default_expanded(summary: &GroupSummary, has_answer: bool) -> bool {
    summary.status == GroupStatus::Running || !has_answer
}

// MARK: - Header

/// A preparation step is named only once it has run this long, so fast
/// sends show the spinner alone.
pub const PREPARING_NOTE_AFTER_MS: i64 = 1_000;
/// The running time shows from its first full second.
pub const TIME_SHOWN_AFTER_MS: i64 = 1_000;

/// What the turn's header line says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessHeader {
    /// Before the first event: the spinner alone, or the preparation note
    /// once the slow step has run a second.
    Waiting { show_preparing: bool },
    /// The first second after the first event: `Thinking…` / `Working…`.
    Now { only_thinking: bool },
    /// `Thinking for X` / `Working for X`, counted from the first event.
    RunningFor {
        only_thinking: bool,
        elapsed_ms: i64,
    },
    /// `Worked for X` (tool calls) or `Thought for X` (thinking only).
    Done { used_tools: bool, wall_ms: i64 },
    /// No usable duration: `Completed`, or how the run ended.
    NoDuration { ended: Option<RunOutcome> },
}

/// Inputs of [`process_header`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HeaderInput {
    pub live: bool,
    /// Live run with no event yet (pre-token).
    pub waiting: bool,
    /// First response event of the live run (epoch ms).
    pub started_at_ms: Option<i64>,
    pub now_ms: i64,
    pub has_tools: bool,
    pub has_thinking: bool,
    /// Turn duration of a finished run; `None` when unknown.
    pub wall_ms: Option<i64>,
    pub outcome: Option<RunOutcome>,
    /// When the pending preparation step (MCP connect, attachments) began.
    pub preparing_since_ms: Option<i64>,
}

/// The header state of a turn.
pub fn process_header(input: HeaderInput) -> ProcessHeader {
    let only_thinking = !input.has_tools && input.has_thinking;
    if input.live {
        if input.waiting {
            let show_preparing = input
                .preparing_since_ms
                .is_some_and(|since| input.now_ms - since >= PREPARING_NOTE_AFTER_MS);
            return ProcessHeader::Waiting { show_preparing };
        }
        let elapsed = (input.now_ms - input.started_at_ms.unwrap_or(input.now_ms)).max(0);
        return if elapsed < TIME_SHOWN_AFTER_MS {
            ProcessHeader::Now { only_thinking }
        } else {
            ProcessHeader::RunningFor {
                only_thinking,
                elapsed_ms: elapsed,
            }
        };
    }
    match input.wall_ms {
        Some(wall_ms) if wall_ms >= 1_000 => ProcessHeader::Done {
            used_tools: input.has_tools,
            wall_ms,
        },
        _ => ProcessHeader::NoDuration {
            ended: input.outcome,
        },
    }
}

/// How a finished run ended early, for its end mark and status word.
pub fn run_ending(
    live: bool,
    status: GroupStatus,
    outcome: Option<RunOutcome>,
) -> Option<RunOutcome> {
    if live {
        None
    } else if status == GroupStatus::Canceled {
        Some(RunOutcome::Cancelled)
    } else if outcome == Some(RunOutcome::Failed) {
        Some(RunOutcome::Failed)
    } else {
        None
    }
}

// MARK: - Durations and the thought ticker

/// Whole minutes and remaining seconds, for "1 min 5 s" copy.
pub fn split_duration(ms: i64) -> (i64, i64) {
    let total = (ms / 1_000).max(0);
    (total / 60, total % 60)
}

/// A tool call's measured duration: "350ms" / "1.2s"; `None` when not
/// measured (zero or absent).
pub fn format_step_duration(ms: Option<i64>) -> Option<String> {
    match ms {
        Some(ms) if ms > 0 && ms < 1_000 => Some(format!("{ms}ms")),
        Some(ms) if ms >= 1_000 => Some(format!("{:.1}s", ms as f64 / 1_000.0)),
        _ => None,
    }
}

/// Turn duration of a saved reply this session did not time: the reply row
/// is written when the run ends, so its gap to the user message is the run
/// time. Only valid for the first reply to that message. Timestamps are RFC
/// 3339, with or without fractional seconds.
pub fn saved_wall_ms(
    user_created_at: Option<&str>,
    reply_created_at: &str,
    is_first_reply: bool,
) -> Option<i64> {
    if !is_first_reply {
        return None;
    }
    let parse = |s: &str| chrono::DateTime::parse_from_rfc3339(s).ok();
    let start = parse(user_created_at?)?;
    let end = parse(reply_created_at)?;
    let ms = (end - start).num_milliseconds();
    (ms >= 0).then_some(ms)
}

/// Streaming reasoning as one line of plain text for the thought ticker:
/// Markdown emphasis, heading, and code marks dropped and whitespace
/// collapsed to single spaces. Character-wise, so the result only grows at
/// its end while the reasoning streams. `None` when there is nothing.
pub fn flatten_thought(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut in_space = false;
    for c in text.chars() {
        if matches!(c, '*' | '_' | '`' | '#' | '>' | '~') {
            continue;
        }
        if c.is_whitespace() {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(c);
            in_space = false;
        }
    }
    let flat = out.trim_start();
    (!flat.is_empty()).then(|| flat.to_string())
}

// MARK: - Entry objects

/// The object column of an entry: what the call acted on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolObject {
    /// Query, file name, URL host, command, `server/tool`, URI.
    Text(String),
    /// An `ask_user` call with this many questions (hosts localize it).
    AskUserQuestions(u32),
}

const WELL_KNOWN_ARGUMENTS: &[&str] = &[
    "query", "path", "url", "input", "prompt", "command", "name", "message",
];

/// The object of a tool call from its name, JSON input and output (a page
/// fetch names its page by title once loaded, by host until then).
/// Labels never expose tool names; this column does.
pub fn tool_object(
    raw_name: &str,
    input_json: Option<&str>,
    output: Option<&str>,
) -> Option<ToolObject> {
    let parsed = parse_tool_name(raw_name);
    let input = input_json
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .and_then(|v| match v {
            serde_json::Value::Object(map) => Some(map),
            _ => None,
        });
    if let Some(server) = parsed.server_name {
        let mut parts = vec![format!("{server}/{}", parsed.tool_name)];
        parts.extend(mcp_argument_summary(input.as_ref()));
        return Some(ToolObject::Text(parts.join(" ")));
    }
    let input = input?;
    let text = match parsed.tool_name.as_str() {
        "read" | "edit" | "write" => string(&input, "path").map(file_name),
        "skill" => string(&input, "name").map(str::to_string),
        "mcp_schema" => join_server_tool(&input),
        "mcp_tool_use" => {
            let arguments = input.get("arguments").and_then(|v| v.as_object());
            let parts: Vec<String> = join_server_tool(&input)
                .into_iter()
                .chain(mcp_argument_summary(arguments))
                .collect();
            (!parts.is_empty()).then(|| parts.join(" "))
        }
        "mcp_resource_read" => string(&input, "uri").map(|uri| match string(&input, "server") {
            Some(server) => format!("{server} {uri}"),
            None => uri.to_string(),
        }),
        "bash" => string(&input, "description")
            .or_else(|| string(&input, "command"))
            .map(str::to_string),
        "ask_user" => {
            return input
                .get("questions")
                .and_then(|v| v.as_array())
                .map(|questions| ToolObject::AskUserQuestions(questions.len() as u32));
        }
        "web_search" => string(&input, "query").map(str::to_string),
        "web_fetch" => output
            .and_then(crate::web_fetch::site_icon::fetch_output_title)
            .or_else(|| string(&input, "url").map(domain)),
        "glob" | "grep" => string(&input, "pattern").map(str::to_string),
        _ => mcp_argument_summary(Some(&input)),
    };
    text.map(ToolObject::Text)
}

type JsonMap = serde_json::Map<String, serde_json::Value>;

fn string<'a>(input: &'a JsonMap, key: &str) -> Option<&'a str> {
    input.get(key)?.as_str().filter(|s| !s.is_empty())
}

fn join_server_tool(input: &JsonMap) -> Option<String> {
    let server = string(input, "server")?;
    Some(match string(input, "tool") {
        Some(tool) => format!("{server}/{tool}"),
        None => server.to_string(),
    })
}

/// The argument a reader recognizes: a well-known one, else the longest
/// short string.
fn mcp_argument_summary(input: Option<&JsonMap>) -> Option<String> {
    let input = input?;
    if let Some(value) = WELL_KNOWN_ARGUMENTS
        .iter()
        .find_map(|key| string(input, key))
    {
        return Some(truncate(value));
    }
    input
        .values()
        .filter_map(|v| v.as_str())
        .filter(|s| !s.is_empty() && s.chars().count() <= 120)
        .max_by_key(|s| s.chars().count())
        .map(truncate)
}

fn truncate(text: &str) -> String {
    const MAX: usize = 80;
    if text.chars().count() > MAX {
        let mut out: String = text.chars().take(MAX).collect();
        out.push('\u{2026}');
        out
    } else {
        text.to_string()
    }
}

fn file_name(path: &str) -> String {
    let path = path.strip_prefix("attachment://").unwrap_or(path);
    match path.rsplit('/').next() {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => path.to_string(),
    }
}

fn domain(url: &str) -> String {
    url::Url::parse(url)
        .ok()
        .and_then(|u| {
            u.host_str()
                .map(|h| h.strip_prefix("www.").unwrap_or(h).to_string())
        })
        .unwrap_or_else(|| url.to_string())
}

#[cfg(test)]
mod tests;
