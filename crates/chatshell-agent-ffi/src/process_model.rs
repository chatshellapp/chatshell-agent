//! The process model of an assistant turn for the mobile transcripts.
//!
//! The grouping, fold/answer split, step lines, statuses, summary, header,
//! and formatting rules are the core's ([`core::process_model`], a port of
//! desktop's `process-group.ts` and `step-grouping.ts`); this is their FFI
//! surface. Hosts keep their own tool-call rows and look them up by id.

use chatshell_agent_core as core;
use core::process_model as pm;

/// Label family of a tool: a running and a done label, and an icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum ToolKind {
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

impl From<pm::ToolLabelKind> for ToolKind {
    fn from(k: pm::ToolLabelKind) -> Self {
        use pm::ToolLabelKind as K;
        match k {
            K::WebSearch => Self::WebSearch,
            K::WebFetch => Self::WebFetch,
            K::Bash => Self::Bash,
            K::KillShell => Self::KillShell,
            K::Read => Self::Read,
            K::Write => Self::Write,
            K::Edit => Self::Edit,
            K::Glob => Self::Glob,
            K::Grep => Self::Grep,
            K::Mcp => Self::Mcp,
            K::McpSchema => Self::McpSchema,
            K::McpResource => Self::McpResource,
            K::AskUser => Self::AskUser,
            K::Skill => Self::Skill,
            K::Generic => Self::Generic,
        }
    }
}

impl From<ToolKind> for pm::ToolLabelKind {
    fn from(k: ToolKind) -> Self {
        use pm::ToolLabelKind as K;
        match k {
            ToolKind::WebSearch => K::WebSearch,
            ToolKind::WebFetch => K::WebFetch,
            ToolKind::Bash => K::Bash,
            ToolKind::KillShell => K::KillShell,
            ToolKind::Read => K::Read,
            ToolKind::Write => K::Write,
            ToolKind::Edit => K::Edit,
            ToolKind::Glob => K::Glob,
            ToolKind::Grep => K::Grep,
            ToolKind::Mcp => K::Mcp,
            ToolKind::McpSchema => K::McpSchema,
            ToolKind::McpResource => K::McpResource,
            ToolKind::AskUser => K::AskUser,
            ToolKind::Skill => K::Skill,
            ToolKind::Generic => K::Generic,
        }
    }
}

/// Status of one process step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum StepState {
    Pending,
    Running,
    Completed,
    Failed,
    Canceled,
    Skipped,
    Blocked,
}

impl From<pm::StepStatus> for StepState {
    fn from(s: pm::StepStatus) -> Self {
        use pm::StepStatus as S;
        match s {
            S::Pending => Self::Pending,
            S::Running => Self::Running,
            S::Completed => Self::Completed,
            S::Failed => Self::Failed,
            S::Canceled => Self::Canceled,
            S::Skipped => Self::Skipped,
            S::Blocked => Self::Blocked,
        }
    }
}

impl From<StepState> for pm::StepStatus {
    fn from(s: StepState) -> Self {
        use pm::StepStatus as S;
        match s {
            StepState::Pending => S::Pending,
            StepState::Running => S::Running,
            StepState::Completed => S::Completed,
            StepState::Failed => S::Failed,
            StepState::Canceled => S::Canceled,
            StepState::Skipped => S::Skipped,
            StepState::Blocked => S::Blocked,
        }
    }
}

/// Status of a turn's whole process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum FoldStatus {
    Running,
    Completed,
    PartiallyFailed,
    Failed,
    Canceled,
    Blocked,
}

impl From<pm::GroupStatus> for FoldStatus {
    fn from(s: pm::GroupStatus) -> Self {
        use pm::GroupStatus as G;
        match s {
            G::Running => Self::Running,
            G::Completed => Self::Completed,
            G::PartiallyFailed => Self::PartiallyFailed,
            G::Failed => Self::Failed,
            G::Canceled => Self::Canceled,
            G::Blocked => Self::Blocked,
        }
    }
}

impl From<FoldStatus> for pm::GroupStatus {
    fn from(s: FoldStatus) -> Self {
        use pm::GroupStatus as G;
        match s {
            FoldStatus::Running => G::Running,
            FoldStatus::Completed => G::Completed,
            FoldStatus::PartiallyFailed => G::PartiallyFailed,
            FoldStatus::Failed => G::Failed,
            FoldStatus::Canceled => G::Canceled,
            FoldStatus::Blocked => G::Blocked,
        }
    }
}

/// How a run ended when it did not complete normally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum TurnEnding {
    Failed,
    Cancelled,
}

impl From<pm::RunOutcome> for TurnEnding {
    fn from(o: pm::RunOutcome) -> Self {
        match o {
            pm::RunOutcome::Failed => Self::Failed,
            pm::RunOutcome::Cancelled => Self::Cancelled,
        }
    }
}

impl From<TurnEnding> for pm::RunOutcome {
    fn from(o: TurnEnding) -> Self {
        match o {
            TurnEnding::Failed => Self::Failed,
            TurnEnding::Cancelled => Self::Cancelled,
        }
    }
}

/// A stored text step (thinking segment or content block) and its place
/// in the turn's shared order.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TurnText {
    pub id: String,
    pub content: String,
    pub order: i64,
}

/// A tool call's id and its place in the shared order.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TurnToolRef {
    pub id: String,
    pub order: i64,
}

/// The rows of one assistant reply.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TurnInput {
    pub message_content: String,
    pub tool_calls: Vec<TurnToolRef>,
    pub thinking: Vec<TurnText>,
    pub content_blocks: Vec<TurnText>,
    /// The thinking segment streaming right now.
    pub active_thinking_id: Option<String>,
    /// The run is still streaming.
    pub live: bool,
}

/// One item of a turn's process, in stream order.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum TurnStep {
    Thinking {
        id: String,
        content: String,
        active: bool,
    },
    /// A tool call; `thinking` led to it and shows as its own entry first.
    Tool {
        id: String,
        thinking: Option<String>,
    },
    /// Text written before or between tool calls.
    Content { id: String, content: String },
}

impl From<pm::ProcessItem> for TurnStep {
    fn from(item: pm::ProcessItem) -> Self {
        match item {
            pm::ProcessItem::Thinking {
                id,
                content,
                active,
            } => Self::Thinking {
                id,
                content,
                active,
            },
            pm::ProcessItem::Tool { id, thinking } => Self::Tool { id, thinking },
            pm::ProcessItem::Content { id, content } => Self::Content { id, content },
        }
    }
}

impl From<TurnStep> for pm::ProcessItem {
    fn from(step: TurnStep) -> Self {
        match step {
            TurnStep::Thinking {
                id,
                content,
                active,
            } => Self::Thinking {
                id,
                content,
                active,
            },
            TurnStep::Tool { id, thinking } => Self::Tool { id, thinking },
            TurnStep::Content { id, content } => Self::Content { id, content },
        }
    }
}

/// A turn split into its process (the fold) and its answer.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TurnLayout {
    pub steps: Vec<TurnStep>,
    pub answer: String,
    pub answer_thinking_open: bool,
}

/// One entry of a step line.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum StepLineEntry {
    Thinking {
        id: String,
        content: String,
        active: bool,
    },
    Tool {
        id: String,
    },
}

impl From<pm::LineEntry> for StepLineEntry {
    fn from(e: pm::LineEntry) -> Self {
        match e {
            pm::LineEntry::Thinking {
                id,
                content,
                active,
            } => Self::Thinking {
                id,
                content,
                active,
            },
            pm::LineEntry::Tool { id } => Self::Tool { id },
        }
    }
}

impl From<StepLineEntry> for pm::LineEntry {
    fn from(e: StepLineEntry) -> Self {
        match e {
            StepLineEntry::Thinking {
                id,
                content,
                active,
            } => Self::Thinking {
                id,
                content,
                active,
            },
            StepLineEntry::Tool { id } => Self::Tool { id },
        }
    }
}

/// What the fold shows: body text, or a step line.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum TurnSegment {
    Content {
        id: String,
        content: String,
    },
    Line {
        id: String,
        entries: Vec<StepLineEntry>,
    },
}

/// A tool entry's kind and status, as a step line reads it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StepLineTool {
    pub id: String,
    pub kind: ToolKind,
    pub state: StepState,
}

/// A step line's icon.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum StepLineIcon {
    Thinking,
    Tool { kind: ToolKind },
}

/// A step line's label.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum StepLineLabel {
    /// The running tool's running label.
    Running {
        kind: ToolKind,
    },
    /// The done label of a page fetch that just loaded at the live end of
    /// the run (named by its title until the next step starts).
    Done {
        kind: ToolKind,
    },
    Thinking,
    /// "Relevant tools have been used".
    ToolsUsed,
    Thought,
}

/// A step line's state.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StepLineInfo {
    pub icon: StepLineIcon,
    pub label: StepLineLabel,
    pub running: bool,
    pub active_entry_id: Option<String>,
    pub thought: Option<String>,
}

/// A tool call's kind and settled status, as the summary reads it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FoldTool {
    pub kind: ToolKind,
    pub state: StepState,
}

/// What the turn is doing right now.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum FoldActive {
    Thinking,
    Tool { kind: ToolKind },
}

/// The summary a process group's header reads.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FoldSummary {
    pub status: FoldStatus,
    pub tool_count: u32,
    pub has_thinking: bool,
    pub active: Option<FoldActive>,
}

impl From<pm::GroupSummary> for FoldSummary {
    fn from(s: pm::GroupSummary) -> Self {
        Self {
            status: s.status.into(),
            tool_count: s.tool_count,
            has_thinking: s.has_thinking,
            active: s.active.map(|a| match a {
                pm::ActiveStep::Thinking => FoldActive::Thinking,
                pm::ActiveStep::Tool(kind) => FoldActive::Tool { kind: kind.into() },
            }),
        }
    }
}

impl From<FoldSummary> for pm::GroupSummary {
    fn from(s: FoldSummary) -> Self {
        Self {
            status: s.status.into(),
            tool_count: s.tool_count,
            has_thinking: s.has_thinking,
            active: s.active.map(|a| match a {
                FoldActive::Thinking => pm::ActiveStep::Thinking,
                FoldActive::Tool { kind } => pm::ActiveStep::Tool(kind.into()),
            }),
        }
    }
}

/// Inputs of [`turn_header`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TurnHeaderInput {
    pub live: bool,
    /// Live run with no event yet.
    pub waiting: bool,
    /// First response event of the live run (epoch ms).
    pub started_at_ms: Option<i64>,
    pub now_ms: i64,
    pub has_tools: bool,
    pub has_thinking: bool,
    /// Turn duration of a finished run.
    pub wall_ms: Option<i64>,
    pub outcome: Option<TurnEnding>,
    /// When the pending preparation step began (epoch ms).
    pub preparing_since_ms: Option<i64>,
}

/// What the turn's header line says.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum TurnHeader {
    Waiting {
        show_preparing: bool,
    },
    Now {
        only_thinking: bool,
    },
    RunningFor {
        only_thinking: bool,
        elapsed_ms: i64,
    },
    Done {
        used_tools: bool,
        wall_ms: i64,
    },
    NoDuration {
        ended: Option<TurnEnding>,
    },
}

/// Whole minutes and remaining seconds of a duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct DurationParts {
    pub minutes: i64,
    pub seconds: i64,
}

/// The object column of an entry.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum ToolObjectValue {
    Text { value: String },
    AskUserQuestions { count: u32 },
}

/// Label family of a stored tool name.
#[uniffi::export]
pub fn tool_kind(raw_name: String) -> ToolKind {
    pm::tool_label_kind(&raw_name).into()
}

/// Step status of a tool call from its stored status; an unoverridden
/// auto-review block wins.
#[uniffi::export]
pub fn tool_step_state(raw_status: Option<String>, blocked_by_review: bool) -> StepState {
    pm::tool_step_status(raw_status.as_deref(), blocked_by_review).into()
}

/// A finished run's unfinished call reads as canceled.
#[uniffi::export]
pub fn settled_step_state(state: StepState, live: bool) -> StepState {
    pm::settled_status(state.into(), live).into()
}

/// Pending and running steps are still at work.
#[uniffi::export]
pub fn step_state_is_active(state: StepState) -> bool {
    pm::StepStatus::from(state).is_active()
}

/// Assembles a turn and splits it into its fold and its answer.
#[uniffi::export]
pub fn build_turn_layout(input: TurnInput) -> TurnLayout {
    let turn = pm::build_turn(&pm::TurnSource {
        message_content: input.message_content,
        tool_calls: input
            .tool_calls
            .into_iter()
            .map(|t| pm::ToolStep {
                id: t.id,
                order: t.order,
            })
            .collect(),
        thinking: input.thinking.into_iter().map(text_step).collect(),
        content_blocks: input.content_blocks.into_iter().map(text_step).collect(),
        active_thinking_id: input.active_thinking_id,
        live: input.live,
    });
    TurnLayout {
        steps: turn.steps.into_iter().map(Into::into).collect(),
        answer: turn.answer,
        answer_thinking_open: turn.answer_thinking_open,
    }
}

fn text_step(t: TurnText) -> pm::TextStep {
    pm::TextStep {
        id: t.id,
        content: t.content,
        order: t.order,
    }
}

/// The fold's body text and step lines.
#[uniffi::export]
pub fn turn_segments(steps: Vec<TurnStep>) -> Vec<TurnSegment> {
    let steps: Vec<pm::ProcessItem> = steps.into_iter().map(Into::into).collect();
    pm::segment_steps(&steps)
        .into_iter()
        .map(|segment| match segment {
            pm::ProcessSegment::Content { id, content } => TurnSegment::Content { id, content },
            pm::ProcessSegment::Line { id, entries } => TurnSegment::Line {
                id,
                entries: entries.into_iter().map(Into::into).collect(),
            },
        })
        .collect()
}

/// A step line's icon, label, and running state. `trailing` marks the
/// run's last segment (where a just-loaded page keeps the line).
#[uniffi::export]
pub fn step_line_info(
    entries: Vec<StepLineEntry>,
    tools: Vec<StepLineTool>,
    live: bool,
    trailing: bool,
) -> StepLineInfo {
    let entries: Vec<pm::LineEntry> = entries.into_iter().map(Into::into).collect();
    let tools: Vec<pm::LineToolView> = tools
        .into_iter()
        .map(|t| pm::LineToolView {
            id: t.id,
            kind: t.kind.into(),
            status: t.state.into(),
        })
        .collect();
    let state = pm::step_line_state(&entries, &tools, live, trailing);
    StepLineInfo {
        icon: match state.icon {
            pm::LineIcon::Thinking => StepLineIcon::Thinking,
            pm::LineIcon::Tool(kind) => StepLineIcon::Tool { kind: kind.into() },
        },
        label: match state.label {
            pm::LineLabel::Running(kind) => StepLineLabel::Running { kind: kind.into() },
            pm::LineLabel::Done(kind) => StepLineLabel::Done { kind: kind.into() },
            pm::LineLabel::Thinking => StepLineLabel::Thinking,
            pm::LineLabel::ToolsUsed => StepLineLabel::ToolsUsed,
            pm::LineLabel::Thought => StepLineLabel::Thought,
        },
        running: state.running,
        active_entry_id: state.active_entry_id,
        thought: state.thought,
    }
}

/// Summarizes a process group from its tool calls (in order) and thinking.
#[uniffi::export]
pub fn summarize_fold(
    live: bool,
    outcome: Option<TurnEnding>,
    thinking_blocks: u32,
    thinking_active: bool,
    tools: Vec<FoldTool>,
) -> FoldSummary {
    let tools: Vec<_> = tools
        .into_iter()
        .map(|t| (t.kind.into(), t.state.into()))
        .collect();
    pm::summarize(
        live,
        outcome.map(Into::into),
        thinking_blocks,
        thinking_active,
        &tools,
    )
    .into()
}

/// Open while running or without an answer; folded behind an answer.
#[uniffi::export]
pub fn fold_default_expanded(summary: FoldSummary, has_answer: bool) -> bool {
    pm::default_expanded(&summary.into(), has_answer)
}

/// The header state of a turn.
#[uniffi::export]
pub fn turn_header(input: TurnHeaderInput) -> TurnHeader {
    match pm::process_header(pm::HeaderInput {
        live: input.live,
        waiting: input.waiting,
        started_at_ms: input.started_at_ms,
        now_ms: input.now_ms,
        has_tools: input.has_tools,
        has_thinking: input.has_thinking,
        wall_ms: input.wall_ms,
        outcome: input.outcome.map(Into::into),
        preparing_since_ms: input.preparing_since_ms,
    }) {
        pm::ProcessHeader::Waiting { show_preparing } => TurnHeader::Waiting { show_preparing },
        pm::ProcessHeader::Now { only_thinking } => TurnHeader::Now { only_thinking },
        pm::ProcessHeader::RunningFor {
            only_thinking,
            elapsed_ms,
        } => TurnHeader::RunningFor {
            only_thinking,
            elapsed_ms,
        },
        pm::ProcessHeader::Done {
            used_tools,
            wall_ms,
        } => TurnHeader::Done {
            used_tools,
            wall_ms,
        },
        pm::ProcessHeader::NoDuration { ended } => TurnHeader::NoDuration {
            ended: ended.map(Into::into),
        },
    }
}

/// How a finished run ended early.
#[uniffi::export]
pub fn turn_ending(
    live: bool,
    status: FoldStatus,
    outcome: Option<TurnEnding>,
) -> Option<TurnEnding> {
    pm::run_ending(live, status.into(), outcome.map(Into::into)).map(Into::into)
}

/// Whole minutes and remaining seconds.
#[uniffi::export]
pub fn split_duration_ms(ms: i64) -> DurationParts {
    let (minutes, seconds) = pm::split_duration(ms);
    DurationParts { minutes, seconds }
}

/// A tool call's measured duration ("350ms", "1.2s"), or `None`.
#[uniffi::export]
pub fn format_step_duration(ms: Option<i64>) -> Option<String> {
    pm::format_step_duration(ms)
}

/// Turn duration of a saved first reply, from the two rows' timestamps.
#[uniffi::export]
pub fn saved_turn_wall_ms(
    user_created_at: Option<String>,
    reply_created_at: String,
    is_first_reply: bool,
) -> Option<i64> {
    pm::saved_wall_ms(
        user_created_at.as_deref(),
        &reply_created_at,
        is_first_reply,
    )
}

/// Streaming reasoning as one line of plain text, or `None`.
#[uniffi::export]
pub fn flatten_thought(text: String) -> Option<String> {
    pm::flatten_thought(&text)
}

/// The server a tool call talks to, as `McpServerIconInfo::server_key`
/// names it; `None` for other tools or while the input lacks the server.
#[uniffi::export]
pub fn mcp_call_server_key(raw_name: String, input_json: Option<String>) -> Option<String> {
    pm::mcp_call_server_key(&raw_name, input_json.as_deref())
}

/// The object column of a tool call (a page fetch names its page by
/// title once `output` has it).
#[uniffi::export]
pub fn tool_call_object(
    raw_name: String,
    input_json: Option<String>,
    output: Option<String>,
) -> Option<ToolObjectValue> {
    pm::tool_object(&raw_name, input_json.as_deref(), output.as_deref()).map(
        |object| match object {
            pm::ToolObject::Text(value) => ToolObjectValue::Text { value },
            pm::ToolObject::AskUserQuestions(count) => ToolObjectValue::AskUserQuestions { count },
        },
    )
}
