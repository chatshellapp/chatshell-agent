//! PowerShell command security analysis (ADR 11 Decision 4).
//!
//! The PowerShell counterpart of [`crate::bash_security`]: the same entry
//! points, callers, and result types, over a `tree-sitter-powershell`
//! parse. Zero IO beyond what the bash analyzer also does (existence and
//! symlink checks of candidate targets); no process is started.
//!
//! What the analyzer cannot prove is reported conservatively (INV-PS-3):
//! a parse error or an over-long command makes `ast_available` false, an
//! unreadable command name makes the directory unprovable and the command
//! unkeyable, and a write or deletion whose paths cannot be bound is a
//! warning — never an `Allow` by omission.
//!
//! Bash-only checks, with no PowerShell counterpart: the newline warning
//! (bash splits commands on newlines the text validators may not see; the
//! PowerShell analysis enumerates every command from the AST), heredoc
//! geometry, and the bash quoting validators (ANSI-C quoting, IFS, brace
//! expansion, zsh builtins).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use tree_sitter::{Node, Parser};

use crate::bash_ast::{Redirect, RedirectAnalysis, RedirectShape, RedirectTarget};
use crate::bash_security::{
    self, AbsorbScope, ClassifiedWarning, CommandClassification, SecurityVerdict, WarningKind,
    WriteScope,
};
use crate::path_policy::{self, WriteBlock};
use crate::shell_dialect::PsEdition;

/// Commands longer than this are not parsed (`ast_available = false`).
const MAX_COMMAND_LENGTH: usize = 10_000;

/// Recent analyses kept by the memo (dialect-tagged by edition).
const ANALYSIS_CACHE_CAPACITY: usize = 32;

// ===========================================================================
// Parsed representation
// ===========================================================================

/// One argument value.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Word {
    /// The value for a literal (quotes removed, known variables such as
    /// `$HOME` substituted); the source text otherwise.
    text: String,
    /// Statically known.
    literal: bool,
    /// `$null` (a discard target).
    null: bool,
}

impl Word {
    fn literal(text: impl Into<String>) -> Self {
        Word {
            text: text.into(),
            literal: true,
            null: false,
        }
    }

    fn dynamic(text: impl Into<String>) -> Self {
        Word {
            text: text.into(),
            literal: false,
            null: false,
        }
    }
}

/// One element after the command name.
#[derive(Debug, Clone)]
enum Element {
    /// `-Name`, or `-Name:value` (`bound`).
    Param {
        /// Lowercase, leading dashes removed.
        name: String,
        /// As spelled (natives receive it verbatim).
        raw: String,
        bound: Option<Vec<Word>>,
    },
    /// An argument: one value, or a comma list.
    Arg(Vec<Word>),
    /// `@splat`: parameters the analysis cannot see.
    Splat,
}

/// How a command is named.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CommandName {
    /// A literal name: the canonical lowercase cmdlet (aliases resolved,
    /// module qualifier removed) or native program (`.exe` removed).
    Literal {
        canonical: String,
        /// Has an executable or script extension, or a path.
        native_or_script: bool,
    },
    /// `& { ... }` / `. { ... }`: the block's commands are analyzed.
    ScriptBlock,
    /// `& $x`, `& (expr)`, a name with escapes: which command runs is not
    /// provable.
    Dynamic(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Invocation {
    Plain,
    /// `& name`
    Call,
    /// `. name` (dot-sourcing: runs in the caller's scope)
    DotSource,
}

#[derive(Debug, Clone)]
struct PsCommand {
    name: CommandName,
    invocation: Invocation,
    elements: Vec<Element>,
    /// Receives pipeline input (a `|` precedes it).
    piped: bool,
    /// `--%`: the rest of the line is passed verbatim.
    stop_parsing: bool,
}

impl PsCommand {
    fn canonical(&self) -> Option<&str> {
        match &self.name {
            CommandName::Literal { canonical, .. } => Some(canonical),
            _ => None,
        }
    }

    fn is(&self, names: &[&str]) -> bool {
        self.canonical().is_some_and(|name| names.contains(&name))
    }

    /// Every argument word (bound parameter values included), in order.
    fn words(&self) -> impl Iterator<Item = &Word> {
        self.elements.iter().flat_map(|element| match element {
            Element::Arg(words) => words.iter().collect::<Vec<_>>(),
            Element::Param {
                bound: Some(words), ..
            } => words.iter().collect(),
            _ => Vec::new(),
        })
    }

    /// The command line words a native program receives (parameters as
    /// spelled), with a dynamic word as `None`.
    fn native_words(&self) -> Vec<Option<String>> {
        let mut out = Vec::new();
        for element in &self.elements {
            match element {
                Element::Param { raw, bound, .. } => {
                    out.push(Some(raw.clone()));
                    for word in bound.iter().flatten() {
                        out.push(word.literal.then(|| word.text.clone()));
                    }
                }
                Element::Arg(words) => {
                    for word in words {
                        out.push(word.literal.then(|| word.text.clone()));
                    }
                }
                Element::Splat => out.push(None),
            }
        }
        out
    }
}

/// A .NET method call (`[IO.File]::Delete(...)`, `$c.DownloadString(...)`).
#[derive(Debug, Clone)]
struct DotNetCall {
    /// Lowercase type name of a static call (`io.file`), else empty.
    type_name: String,
    /// Lowercase method name.
    method: String,
    args: Vec<Word>,
}

#[derive(Debug, Clone)]
struct PsRedirect {
    shape: RedirectShape,
    target: Option<Word>,
}

/// Everything the entry points need, from one parse.
#[derive(Debug)]
struct PsAnalysis {
    ast_available: bool,
    commands: Vec<PsCommand>,
    calls: Vec<DotNetCall>,
    redirects: Vec<PsRedirect>,
    /// A command whose name is not provable.
    unreadable_command_name: bool,
    /// `[Environment]::CurrentDirectory` is written.
    sets_process_directory: bool,
    classification: CommandClassification,
}

// ===========================================================================
// Parsing
// ===========================================================================

thread_local! {
    static PARSER: std::cell::RefCell<Option<Parser>> = const { std::cell::RefCell::new(None) };
}

fn parse(command: &str) -> Option<tree_sitter::Tree> {
    PARSER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let mut parser = Parser::new();
            parser
                .set_language(&tree_sitter_powershell::LANGUAGE.into())
                .ok()?;
            *slot = Some(parser);
        }
        slot.as_mut()?.parse(command, None)
    })
}

/// The memoized analysis of `command` under `edition`.
fn analysis(command: &str, edition: PsEdition) -> Arc<PsAnalysis> {
    type Cache = Mutex<VecDeque<((PsEdition, String), Arc<PsAnalysis>)>>;
    static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(VecDeque::new()));
    let key = (edition, command.to_string());
    if let Some((_, hit)) = CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(k, _)| *k == key)
    {
        return hit.clone();
    }
    let result = Arc::new(analyze(command, edition));
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if !cache.iter().any(|(k, _)| *k == key) {
        if cache.len() >= ANALYSIS_CACHE_CAPACITY {
            cache.pop_front();
        }
        cache.push_back((key, result.clone()));
    }
    result
}

struct Walker<'a> {
    src: &'a str,
    edition: PsEdition,
    commands: Vec<PsCommand>,
    calls: Vec<DotNetCall>,
    redirects: Vec<PsRedirect>,
    errors: bool,
    unreadable: bool,
    sets_process_directory: bool,
}

fn analyze(command: &str, edition: PsEdition) -> PsAnalysis {
    let mut walker = Walker {
        src: command,
        edition,
        commands: Vec::new(),
        calls: Vec::new(),
        redirects: Vec::new(),
        errors: false,
        unreadable: false,
        sets_process_directory: false,
    };
    let parsed = (!command.is_empty() && command.len() <= MAX_COMMAND_LENGTH)
        .then(|| parse(command))
        .flatten();
    let ast_available = match &parsed {
        Some(tree) => {
            walker.walk(tree.root_node());
            !walker.errors && !tree.root_node().has_error()
        }
        None => false,
    };
    let mut analysis = PsAnalysis {
        ast_available,
        commands: walker.commands,
        calls: walker.calls,
        redirects: walker.redirects,
        unreadable_command_name: walker.unreadable,
        sets_process_directory: walker.sets_process_directory,
        classification: CommandClassification {
            verdict: SecurityVerdict::Allow,
            ast_available,
            warnings: Vec::new(),
            redirects: None,
            unreadable_command_name: false,
        },
    };
    analysis.classification = classify(command, edition, &analysis);
    analysis
}

impl Walker<'_> {
    fn text(&self, node: Node) -> &str {
        &self.src[node.byte_range()]
    }

    fn walk(&mut self, node: Node) {
        if node.is_error() || node.is_missing() {
            self.errors = true;
        }
        match node.kind() {
            "command" => self.command(node),
            "invokation_expression" => self.invocation(node),
            "redirection" => self.redirection(node),
            "assignment_expression" => {
                let target = node
                    .child(0)
                    .map(|n| self.text(n).to_ascii_lowercase())
                    .unwrap_or_default();
                if target.contains("currentdirectory") {
                    self.sets_process_directory = true;
                }
            }
            _ => {}
        }
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.walk(child);
        }
    }

    fn command(&mut self, node: Node) {
        let mut invocation = Invocation::Plain;
        let mut name = None;
        let mut elements = Vec::new();
        let mut stop_parsing = false;
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            match child.kind() {
                "command_invokation_operator" => {
                    invocation = match self.text(child).trim() {
                        "." => Invocation::DotSource,
                        _ => Invocation::Call,
                    };
                }
                "command_name" => name = Some(self.literal_name(self.text(child))),
                "command_name_expr" => name = Some(self.name_expr(child)),
                "command_elements" => {
                    let (parsed, stops) = self.elements(child);
                    elements = parsed;
                    stop_parsing |= stops;
                }
                _ => {}
            }
        }
        let name = name.unwrap_or_else(|| CommandName::Dynamic(self.text(node).to_string()));
        if matches!(name, CommandName::Dynamic(_)) {
            self.unreadable = true;
        }
        let piped = node.prev_sibling().is_some_and(|prev| prev.kind() == "|");
        self.commands.push(PsCommand {
            name,
            invocation,
            elements,
            piped,
            stop_parsing,
        });
    }

    fn literal_name(&self, spelled: &str) -> CommandName {
        if spelled.contains(['`', '$', '\'', '"', '(', '{']) {
            return CommandName::Dynamic(spelled.to_string());
        }
        let (canonical, native_or_script) = canonical_command(spelled, self.edition);
        CommandName::Literal {
            canonical,
            native_or_script,
        }
    }

    fn name_expr(&self, node: Node) -> CommandName {
        let mut cursor = node.walk();
        for child in node.named_children(&mut cursor) {
            match child.kind() {
                "command_name" => return self.literal_name(self.text(child)),
                "string_literal" => {
                    let word = self.string_word(child);
                    return if word.literal {
                        self.literal_name(&word.text)
                    } else {
                        CommandName::Dynamic(word.text)
                    };
                }
                "script_block" => return CommandName::ScriptBlock,
                _ => {}
            }
        }
        if self.text(node).trim_start().starts_with('{') {
            return CommandName::ScriptBlock;
        }
        CommandName::Dynamic(self.text(node).to_string())
    }

    fn elements(&mut self, node: Node) -> (Vec<Element>, bool) {
        let mut elements: Vec<Element> = Vec::new();
        let mut pending_bound: Option<usize> = None;
        let mut join_next = false;
        let mut stop_parsing = false;
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            match child.kind() {
                "command_argument_sep" | "comment" => {}
                "," => join_next = true,
                // Collected by the tree walk, wherever they attach.
                "redirection" => {}
                "stop_parsing" | "verbatim_command_argument" => {
                    stop_parsing = true;
                    elements.push(Element::Arg(vec![Word::dynamic(self.text(child))]));
                }
                "command_parameter" => {
                    let raw = self.text(child).to_string();
                    let colon = raw.ends_with(':')
                        || (0..child.child_count())
                            .filter_map(|i| child.child(i))
                            .any(|c| c.kind() == ":");
                    let name = raw
                        .trim_start_matches(['-', '\u{2013}', '\u{2014}', '\u{2015}'])
                        .trim_end_matches(':')
                        .to_ascii_lowercase();
                    elements.push(Element::Param {
                        name,
                        raw,
                        bound: None,
                    });
                    pending_bound = colon.then_some(elements.len() - 1);
                    join_next = false;
                }
                _ => {
                    let text = self.text(child);
                    let splat = text.strip_prefix('@').is_some_and(|rest| {
                        rest.starts_with(|c: char| c.is_alphanumeric() || c == '_')
                    });
                    if splat {
                        elements.push(Element::Splat);
                        continue;
                    }
                    let words = self.words(child);
                    if let Some(index) = pending_bound.take() {
                        if let Element::Param { bound, .. } = &mut elements[index] {
                            *bound = Some(words);
                        }
                        continue;
                    }
                    if join_next && let Some(Element::Arg(last)) = elements.last_mut() {
                        last.extend(words);
                    } else {
                        elements.push(Element::Arg(words));
                    }
                    join_next = false;
                }
            }
        }
        (elements, stop_parsing)
    }

    fn redirection(&mut self, node: Node) {
        let mut operator = String::new();
        let mut merging = false;
        let mut target = None;
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            match child.kind() {
                "file_redirection_operator" => operator = self.text(child).trim().to_string(),
                "merging_redirection_operator" => {
                    operator = self.text(child).trim().to_string();
                    merging = true;
                }
                "redirected_file_name" => {
                    let mut inner = child.walk();
                    let words: Vec<Word> = child
                        .named_children(&mut inner)
                        .filter(|n| n.kind() != "command_argument_sep")
                        .flat_map(|n| self.words(n))
                        .collect();
                    target = match words.len() {
                        0 => None,
                        1 => words.into_iter().next(),
                        _ => Some(Word::dynamic(self.text(child).trim())),
                    };
                }
                _ => {}
            }
        }
        let shape = if merging {
            RedirectShape::FdDup
        } else if operator.ends_with(">>") {
            RedirectShape::Append
        } else if operator.ends_with('>') {
            RedirectShape::Output
        } else {
            RedirectShape::Other
        };
        self.redirects.push(PsRedirect { shape, target });
    }

    fn invocation(&mut self, node: Node) {
        let mut type_name = String::new();
        let mut method = String::new();
        let mut args = Vec::new();
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            match child.kind() {
                "type_literal" => {
                    type_name = self
                        .text(child)
                        .trim_matches(['[', ']'])
                        .trim()
                        .to_ascii_lowercase();
                }
                "member_name" => method = self.text(child).trim().to_ascii_lowercase(),
                "argument_list" => args = self.call_args(child),
                _ => {}
            }
        }
        if type_name.contains("environment") && method == "setcurrentdirectory" {
            self.sets_process_directory = true;
        }
        self.calls.push(DotNetCall {
            type_name,
            method,
            args,
        });
    }

    fn call_args(&self, node: Node) -> Vec<Word> {
        let mut out = Vec::new();
        let mut stack = vec![node];
        while let Some(current) = stack.pop() {
            if current.kind() == "argument_expression" {
                out.push(self.word(current));
                continue;
            }
            let mut cursor = current.walk();
            let children: Vec<Node> = current.named_children(&mut cursor).collect();
            stack.extend(children.into_iter().rev());
        }
        out
    }

    /// The values of an argument node (a comma list yields several).
    fn words(&self, node: Node) -> Vec<Word> {
        if node.kind() == "array_literal_expression" {
            let mut cursor = node.walk();
            let parts: Vec<Node> = node
                .named_children(&mut cursor)
                .filter(|n| n.kind() != "comment")
                .collect();
            if parts.len() > 1 {
                return parts.into_iter().flat_map(|n| self.words(n)).collect();
            }
        }
        vec![self.word(node)]
    }

    /// One value: literal when statically known.
    fn word(&self, node: Node) -> Word {
        let text = self.text(node);
        match node.kind() {
            "generic_token" => {
                if text.contains(['$', '`', '(', '@']) {
                    Word::dynamic(text)
                } else {
                    Word::literal(text)
                }
            }
            "string_literal" => self.string_word(node),
            "variable" | "braced_variable" => variable_word(text),
            "integer_literal" | "decimal_integer_literal" | "real_literal" => Word::literal(text),
            _ => {
                // Unwrap single-child expression wrappers down to a value.
                let mut cursor = node.walk();
                let named: Vec<Node> = node.named_children(&mut cursor).collect();
                if named.len() == 1 {
                    return self.word(named[0]);
                }
                Word::dynamic(text)
            }
        }
    }

    fn string_word(&self, node: Node) -> Word {
        let text = self.text(node);
        let mut cursor = node.walk();
        let inner: Vec<Node> = node.named_children(&mut cursor).collect();
        let kind = inner.first().map_or("", |n| n.kind());
        match kind {
            "verbatim_string_characters" => {
                let body = text
                    .strip_prefix('\'')
                    .and_then(|t| t.strip_suffix('\''))
                    .unwrap_or(text);
                Word::literal(body.replace("''", "'"))
            }
            "verbatim_here_string_characters" => Word::literal(here_body(text)),
            "expandable_string_literal" | "expandable_here_string_literal" => {
                let literal_node = inner[0];
                let here = kind == "expandable_here_string_literal";
                let body = if here {
                    here_body(text)
                } else {
                    text.strip_prefix('"')
                        .and_then(|t| t.strip_suffix('"'))
                        .unwrap_or(text)
                        .to_string()
                };
                self.expand(literal_node, &body)
            }
            _ => Word::dynamic(text),
        }
    }

    /// An expandable string's value when its only expansions are known
    /// variables and it has no escapes or sub-expressions.
    fn expand(&self, node: Node, body: &str) -> Word {
        if body.contains('`') {
            return Word::dynamic(body);
        }
        let mut cursor = node.walk();
        let mut out = body.to_string();
        for child in node.named_children(&mut cursor) {
            match child.kind() {
                "variable" | "braced_variable" => {
                    let name = self.text(child);
                    match known_variable(name) {
                        Some(value) => out = out.replacen(name, &value, 1),
                        None => return Word::dynamic(body),
                    }
                }
                _ => return Word::dynamic(body),
            }
        }
        if out.contains("$(") {
            return Word::dynamic(body);
        }
        Word::literal(out)
    }
}

fn here_body(text: &str) -> String {
    let inner = text
        .trim_start_matches('@')
        .trim_start_matches(['\'', '"'])
        .trim_end_matches('@')
        .trim_end_matches(['\'', '"']);
    inner.trim_matches(['\r', '\n']).to_string()
}

fn variable_word(text: &str) -> Word {
    if text.eq_ignore_ascii_case("$null") {
        return Word {
            text: text.to_string(),
            literal: false,
            null: true,
        };
    }
    match known_variable(text) {
        Some(value) => Word::literal(value),
        None => Word::dynamic(text),
    }
}

/// Variables whose value the host knows: the profile directory and the
/// Windows system locations.
fn known_variable(spelled: &str) -> Option<String> {
    let name = spelled
        .trim_start_matches('$')
        .trim_start_matches('{')
        .trim_end_matches('}')
        .to_ascii_lowercase();
    let env = |key: &str, default: &str| {
        std::env::var(key)
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| default.to_string())
    };
    match name.as_str() {
        "home" | "env:home" | "env:userprofile" => {
            dirs::home_dir().map(|home| home.display().to_string())
        }
        "env:systemdrive" if cfg!(windows) => Some(env("SystemDrive", "C:")),
        "env:systemroot" | "env:windir" if cfg!(windows) => Some(env("SystemRoot", "C:\\Windows")),
        _ => None,
    }
}

// ===========================================================================
// Command names
// ===========================================================================

/// Aliases built into both editions on Windows (lowercase).
const ALIASES: &[(&str, &str)] = &[
    ("?", "where-object"),
    ("%", "foreach-object"),
    ("cat", "get-content"),
    ("cd", "set-location"),
    ("chdir", "set-location"),
    ("clc", "clear-content"),
    ("cli", "clear-item"),
    ("copy", "copy-item"),
    ("cp", "copy-item"),
    ("cpi", "copy-item"),
    ("del", "remove-item"),
    ("dir", "get-childitem"),
    ("echo", "write-output"),
    ("epcsv", "export-csv"),
    ("erase", "remove-item"),
    ("etsn", "enter-pssession"),
    ("gc", "get-content"),
    ("gci", "get-childitem"),
    ("ghy", "get-history"),
    ("gl", "get-location"),
    ("h", "get-history"),
    ("history", "get-history"),
    ("icm", "invoke-command"),
    ("iex", "invoke-expression"),
    ("ihy", "invoke-history"),
    ("ii", "invoke-item"),
    ("ipmo", "import-module"),
    ("irm", "invoke-restmethod"),
    ("iwr", "invoke-webrequest"),
    ("kill", "stop-process"),
    ("ls", "get-childitem"),
    ("mi", "move-item"),
    ("move", "move-item"),
    ("mv", "move-item"),
    ("nal", "new-alias"),
    ("ni", "new-item"),
    ("nsn", "new-pssession"),
    ("popd", "pop-location"),
    ("pushd", "push-location"),
    ("pwd", "get-location"),
    ("r", "invoke-history"),
    ("rd", "remove-item"),
    ("ren", "rename-item"),
    ("ri", "remove-item"),
    ("rm", "remove-item"),
    ("rmdir", "remove-item"),
    ("rni", "rename-item"),
    ("sajb", "start-job"),
    ("sal", "set-alias"),
    ("saps", "start-process"),
    ("si", "set-item"),
    ("sl", "set-location"),
    ("sleep", "start-sleep"),
    ("sp", "set-itemproperty"),
    ("spps", "stop-process"),
    ("start", "start-process"),
    ("tee", "tee-object"),
    ("type", "get-content"),
    ("write", "write-output"),
];

/// Aliases only Windows PowerShell 5.1 has (7 runs the native program).
const DESKTOP_ALIASES: &[(&str, &str)] = &[
    ("ac", "add-content"),
    ("curl", "invoke-webrequest"),
    ("sc", "set-content"),
    ("wget", "invoke-webrequest"),
];

/// Extensions that make a name a program or script rather than a cmdlet.
const EXECUTABLE_EXTENSIONS: &[&str] = &[".exe", ".com", ".cmd", ".bat"];

/// Canonical lowercase name of a literally spelled command and whether it
/// names a program or script (an extension or a path). Module-qualified
/// cmdlets lose the module; programs lose `.exe`-style extensions.
fn canonical_command(spelled: &str, edition: PsEdition) -> (String, bool) {
    let lower = spelled.trim().to_lowercase();
    let has_path = lower.contains(['\\', '/']);
    let base = lower
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(&lower)
        .to_string();
    // `Microsoft.PowerShell.Management\Remove-Item`: a module qualifier is
    // a dotted name without drive or relative markers.
    let module_qualified = has_path
        && lower.matches(['\\', '/']).count() == 1
        && !lower.starts_with(['.', '\\', '/', '~'])
        && !lower.contains(':')
        && !base.contains('.');
    let mut native_or_script = has_path && !module_qualified;
    let mut name = base.clone();
    for ext in EXECUTABLE_EXTENSIONS {
        if let Some(stem) = base.strip_suffix(ext) {
            name = stem.to_string();
            native_or_script = true;
        }
    }
    if base.ends_with(".ps1") || base.ends_with(".psm1") {
        native_or_script = true;
    }
    if !native_or_script {
        let alias = ALIASES
            .iter()
            .chain(
                DESKTOP_ALIASES
                    .iter()
                    .filter(|_| edition == PsEdition::Desktop),
            )
            .find(|(alias, _)| *alias == name)
            .map(|(_, cmdlet)| cmdlet.to_string());
        if let Some(cmdlet) = alias {
            return (cmdlet, false);
        }
    }
    (name, native_or_script)
}

// ===========================================================================
// Parameter binding
// ===========================================================================

/// What the analysis knows about one cmdlet's parameters (lowercase).
struct CmdletSpec {
    name: &'static str,
    positional: &'static [&'static str],
    values: &'static [&'static str],
    switches: &'static [&'static str],
    aliases: &'static [(&'static str, &'static str)],
}

const COMMON_VALUES: &[&str] = &[
    "erroraction",
    "warningaction",
    "informationaction",
    "progressaction",
    "errorvariable",
    "warningvariable",
    "informationvariable",
    "outvariable",
    "outbuffer",
    "pipelinevariable",
];
const COMMON_SWITCHES: &[&str] = &["verbose", "debug", "whatif", "confirm"];
const COMMON_ALIASES: &[(&str, &str)] = &[
    ("ea", "erroraction"),
    ("wa", "warningaction"),
    ("infa", "informationaction"),
    ("proga", "progressaction"),
    ("ev", "errorvariable"),
    ("wv", "warningvariable"),
    ("iv", "informationvariable"),
    ("ov", "outvariable"),
    ("ob", "outbuffer"),
    ("pv", "pipelinevariable"),
    ("vb", "verbose"),
    ("db", "debug"),
    ("wi", "whatif"),
    ("cf", "confirm"),
];
const LITERAL_PATH_ALIASES: &[(&str, &str)] = &[("pspath", "literalpath"), ("lp", "literalpath")];
const ITEM_FILTERS: &[&str] = &["filter", "include", "exclude", "credential"];

macro_rules! cat {
    ($($part:expr),* $(,)?) => {{
        const PARTS: &[&[&str]] = &[$($part),*];
        const LEN: usize = {
            let mut len = 0;
            let mut i = 0;
            while i < PARTS.len() {
                len += PARTS[i].len();
                i += 1;
            }
            len
        };
        const OUT: [&str; LEN] = {
            let mut out = [""; LEN];
            let mut n = 0;
            let mut i = 0;
            while i < PARTS.len() {
                let mut j = 0;
                while j < PARTS[i].len() {
                    out[n] = PARTS[i][j];
                    n += 1;
                    j += 1;
                }
                i += 1;
            }
            out
        };
        &OUT
    }};
}

const WEB_VALUES: &[&str] = &[
    "uri",
    "method",
    "custommethod",
    "body",
    "headers",
    "outfile",
    "infile",
    "contenttype",
    "useragent",
    "websession",
    "sessionvariable",
    "credential",
    "certificate",
    "certificatethumbprint",
    "proxy",
    "proxycredential",
    "timeoutsec",
    "connectiontimeoutseconds",
    "operationtimeoutseconds",
    "maximumredirection",
    "maximumretrycount",
    "retryintervalsec",
    "transferencoding",
    "form",
    "authentication",
    "token",
    "sslprotocol",
    "httpversion",
    "unixsocket",
    "responseheadersvariable",
    "statuscodevariable",
    "maximumfollowrellink",
];
const WEB_SWITCHES: &[&str] = &[
    "usebasicparsing",
    "usedefaultcredentials",
    "disablekeepalive",
    "skipcertificatecheck",
    "skipheadervalidation",
    "skiphttperrorcheck",
    "passthru",
    "allowunencryptedauthentication",
    "noproxy",
    "preserveauthorizationonredirect",
    "allowinsecureredirect",
    "resume",
    "followrellink",
];

const SPECS: &[CmdletSpec] = &[
    CmdletSpec {
        name: "remove-item",
        positional: &["path"],
        values: cat!(&["path", "literalpath", "stream"], ITEM_FILTERS),
        switches: &["recurse", "force"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "clear-item",
        positional: &["path"],
        values: cat!(&["path", "literalpath"], ITEM_FILTERS),
        switches: &["force"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "move-item",
        positional: &["path", "destination"],
        values: cat!(&["path", "literalpath", "destination"], ITEM_FILTERS),
        switches: &["force", "passthru"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "copy-item",
        positional: &["path", "destination"],
        values: cat!(
            &[
                "path",
                "literalpath",
                "destination",
                "fromsession",
                "tosession"
            ],
            ITEM_FILTERS
        ),
        switches: &["recurse", "force", "passthru", "container"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "rename-item",
        positional: &["path", "newname"],
        values: &["path", "literalpath", "newname", "credential"],
        switches: &["force", "passthru"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "new-item",
        positional: &["path"],
        values: &["path", "name", "itemtype", "value", "credential"],
        switches: &["force"],
        aliases: &[("type", "itemtype"), ("target", "value")],
    },
    CmdletSpec {
        name: "set-item",
        positional: &["path", "value"],
        values: cat!(&["path", "literalpath", "value"], ITEM_FILTERS),
        switches: &["force", "passthru"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "set-content",
        positional: &["path", "value"],
        values: cat!(
            &["path", "literalpath", "value", "encoding", "stream"],
            ITEM_FILTERS
        ),
        switches: &["force", "passthru", "nonewline", "asbytestream"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "add-content",
        positional: &["path", "value"],
        values: cat!(
            &["path", "literalpath", "value", "encoding", "stream"],
            ITEM_FILTERS
        ),
        switches: &["force", "passthru", "nonewline", "asbytestream"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "clear-content",
        positional: &["path"],
        values: cat!(&["path", "literalpath", "stream"], ITEM_FILTERS),
        switches: &["force"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "out-file",
        positional: &["filepath", "encoding"],
        values: &[
            "filepath",
            "literalpath",
            "encoding",
            "width",
            "inputobject",
        ],
        switches: &["append", "force", "noclobber", "nonewline"],
        aliases: &[
            ("path", "filepath"),
            ("pspath", "literalpath"),
            ("lp", "literalpath"),
        ],
    },
    CmdletSpec {
        name: "tee-object",
        positional: &["filepath"],
        values: &[
            "filepath",
            "literalpath",
            "variable",
            "inputobject",
            "encoding",
        ],
        switches: &["append"],
        aliases: &[
            ("path", "filepath"),
            ("pspath", "literalpath"),
            ("lp", "literalpath"),
        ],
    },
    CmdletSpec {
        name: "export-csv",
        positional: &["path", "delimiter"],
        values: &[
            "path",
            "literalpath",
            "inputobject",
            "delimiter",
            "encoding",
            "quotefields",
            "usequotes",
        ],
        switches: &[
            "append",
            "force",
            "noclobber",
            "notypeinformation",
            "includetypeinformation",
            "useculture",
            "noheader",
        ],
        aliases: &[
            ("pspath", "literalpath"),
            ("lp", "literalpath"),
            ("nti", "notypeinformation"),
        ],
    },
    CmdletSpec {
        name: "export-clixml",
        positional: &["path"],
        values: &["path", "literalpath", "inputobject", "depth", "encoding"],
        switches: &["force", "noclobber"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "expand-archive",
        positional: &["path", "destinationpath"],
        values: &["path", "literalpath", "destinationpath"],
        switches: &["force", "passthru"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "compress-archive",
        positional: &["path", "destinationpath"],
        values: &["path", "literalpath", "destinationpath", "compressionlevel"],
        switches: &["update", "force", "passthru"],
        aliases: LITERAL_PATH_ALIASES,
    },
    CmdletSpec {
        name: "invoke-webrequest",
        positional: &["uri"],
        values: WEB_VALUES,
        switches: WEB_SWITCHES,
        aliases: &[],
    },
    CmdletSpec {
        name: "invoke-restmethod",
        positional: &["uri"],
        values: WEB_VALUES,
        switches: WEB_SWITCHES,
        aliases: &[],
    },
    CmdletSpec {
        name: "start-bitstransfer",
        positional: &["source", "destination"],
        values: &[
            "source",
            "destination",
            "displayname",
            "description",
            "priority",
            "transfertype",
            "credential",
            "proxyusage",
            "proxylist",
            "proxybypass",
            "proxycredential",
            "proxyauthentication",
            "authentication",
            "retryinterval",
            "retrytimeout",
            "maxdownloadtime",
            "certstorelocation",
            "certstorename",
            "certhash",
            "customheaders",
        ],
        switches: &["asynchronous", "suspended", "usestoredcredential"],
        aliases: &[],
    },
    CmdletSpec {
        name: "start-process",
        positional: &["filepath", "argumentlist"],
        values: &[
            "filepath",
            "argumentlist",
            "verb",
            "workingdirectory",
            "credential",
            "windowstyle",
            "redirectstandardinput",
            "redirectstandardoutput",
            "redirectstandarderror",
            "environment",
        ],
        switches: &[
            "wait",
            "passthru",
            "nonewwindow",
            "loaduserprofile",
            "usenewenvironment",
        ],
        aliases: &[
            ("path", "filepath"),
            ("args", "argumentlist"),
            ("lup", "loaduserprofile"),
            ("nnw", "nonewwindow"),
            ("rsi", "redirectstandardinput"),
            ("rso", "redirectstandardoutput"),
            ("rse", "redirectstandarderror"),
        ],
    },
];

fn spec_for(name: &str) -> Option<&'static CmdletSpec> {
    SPECS.iter().find(|spec| spec.name == name)
}

/// The parameters of one cmdlet invocation, bound like PowerShell does
/// (case-insensitive, unique prefixes, positional order).
#[derive(Debug, Default)]
struct Binding {
    values: Vec<(&'static str, Vec<Word>)>,
    switches: Vec<&'static str>,
    /// A parameter or argument the analysis cannot place.
    uncertain: bool,
}

impl Binding {
    fn get(&self, name: &str) -> impl Iterator<Item = &Word> {
        self.values
            .iter()
            .filter(move |(n, _)| *n == name)
            .flat_map(|(_, words)| words.iter())
    }

    fn has(&self, name: &str) -> bool {
        self.values.iter().any(|(n, _)| *n == name)
    }

    fn switch(&self, name: &str) -> bool {
        self.switches.contains(&name)
    }
}

/// Resolve a spelled parameter name to its canonical name.
fn resolve_param(spec: &CmdletSpec, spelled: &str) -> Option<&'static str> {
    let all = || {
        spec.values
            .iter()
            .chain(spec.switches)
            .chain(COMMON_VALUES)
            .chain(COMMON_SWITCHES)
            .copied()
    };
    if let Some(exact) = all().find(|name| *name == spelled) {
        return Some(exact);
    }
    if let Some((_, canonical)) = spec
        .aliases
        .iter()
        .chain(COMMON_ALIASES)
        .find(|(alias, _)| *alias == spelled)
    {
        return Some(canonical);
    }
    if spelled.is_empty() {
        return None;
    }
    let mut matches: Vec<&'static str> = all().filter(|name| name.starts_with(spelled)).collect();
    matches.sort_unstable();
    matches.dedup();
    (matches.len() == 1).then(|| matches[0])
}

fn bind(command: &PsCommand, spec: &'static CmdletSpec) -> Binding {
    let mut binding = Binding::default();
    let mut loose: Vec<Vec<Word>> = Vec::new();
    let mut index = 0;
    let elements = &command.elements;
    while index < elements.len() {
        match &elements[index] {
            Element::Splat => binding.uncertain = true,
            Element::Arg(words) => loose.push(words.clone()),
            Element::Param { name, bound, .. } => match resolve_param(spec, name) {
                None => binding.uncertain = true,
                Some(canonical)
                    if spec.switches.contains(&canonical)
                        || COMMON_SWITCHES.contains(&canonical) =>
                {
                    binding.switches.push(canonical);
                }
                Some(canonical) => match bound {
                    Some(words) => binding.values.push((canonical, words.clone())),
                    None => match elements.get(index + 1) {
                        Some(Element::Arg(words)) => {
                            binding.values.push((canonical, words.clone()));
                            index += 1;
                        }
                        _ => binding.uncertain = true,
                    },
                },
            },
        }
        index += 1;
    }
    let mut positions = spec
        .positional
        .iter()
        .filter(|name| !binding.has(name))
        .copied()
        .collect::<Vec<_>>()
        .into_iter();
    for words in loose {
        match positions.next() {
            Some(name) => binding.values.push((name, words)),
            None => binding.uncertain = true,
        }
    }
    binding
}

// ===========================================================================
// Paths
// ===========================================================================

/// What a path word names.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PsPath {
    /// A filesystem path in the host's spelling.
    File(String),
    /// `$null`, `NUL`: output is discarded.
    Null,
    /// A raw device (`\\.\PhysicalDrive0`).
    Device(String),
    /// A provider path that is not the filesystem (`HKLM:\`, `Env:`).
    NonFile,
    /// Not statically known (variables, sub-expressions, 8.3 short names):
    /// the source text, separators in host spelling.
    Unprovable(String),
}

/// Host path separator conversion.
fn host_separators(path: &str) -> String {
    if cfg!(windows) {
        path.replace('/', "\\")
    } else {
        path.replace('\\', "/")
    }
}

/// Classify and normalize a path word.
fn ps_path(word: &Word) -> PsPath {
    if word.null {
        return PsPath::Null;
    }
    if !word.literal {
        return PsPath::Unprovable(host_separators(&word.text));
    }
    normalize_ps_path(&word.text)
}

fn normalize_ps_path(raw: &str) -> PsPath {
    let mut path = raw.trim().to_string();
    let lower = path.to_ascii_lowercase();
    for prefix in ["microsoft.powershell.core\\filesystem::", "filesystem::"] {
        if lower.starts_with(prefix) {
            path = path[prefix.len()..].to_string();
            break;
        }
    }
    let lower = path.to_ascii_lowercase();
    if lower == "nul" || lower == "\\\\.\\nul" || lower == "//./nul" {
        return PsPath::Null;
    }
    if lower.starts_with("registry::") {
        return PsPath::NonFile;
    }
    if let Some(rest) = lower
        .strip_prefix("\\\\.\\")
        .or_else(|| lower.strip_prefix("//./"))
        .or_else(|| lower.strip_prefix("\\\\?\\globalroot"))
    {
        return PsPath::Device(rest.to_string());
    }
    if let Some(rest) = path
        .strip_prefix("\\\\?\\UNC\\")
        .or_else(|| path.strip_prefix("\\\\?\\unc\\"))
    {
        path = format!("\\\\{rest}");
    } else if let Some(rest) = path.strip_prefix("\\\\?\\") {
        path = rest.to_string();
    }
    // A provider drive with a multi-letter name (`HKLM:`, `Env:`, `Cert:`).
    if let Some(colon) = path.find(':')
        && colon >= 2
        && path[..colon].chars().all(|c| c.is_ascii_alphanumeric())
    {
        return PsPath::NonFile;
    }
    if (path == "~" || path.starts_with("~\\") || path.starts_with("~/"))
        && let Some(home) = dirs::home_dir()
    {
        path = format!("{}{}", home.display(), &path[1..]);
    }
    // An alternate data stream (`file.txt:stream`) writes the file.
    let drive_len = if path.len() >= 2 && path.as_bytes()[1] == b':' {
        2
    } else {
        0
    };
    if let Some(colon) = path[drive_len..].find(':') {
        path.truncate(drive_len + colon);
    }
    // 8.3 short names (`PROGRA~1`) cannot be placed without the disk.
    if path.split(['\\', '/']).any(|part| {
        part.contains('~')
            && part
                .rsplit('~')
                .next()
                .is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()))
    }) {
        return PsPath::Unprovable(host_separators(&path));
    }
    if path.contains(['*', '?']) {
        return PsPath::Unprovable(host_separators(&path));
    }
    PsPath::File(host_separators(&path))
}

/// A catastrophic deletion root named by `word`, if any.
fn catastrophic_root(word: &Word) -> Option<&'static str> {
    if !word.literal {
        return None;
    }
    let raw = word.text.trim().to_ascii_lowercase().replace('/', "\\");
    let raw = raw
        .strip_prefix("microsoft.powershell.core\\filesystem::")
        .or_else(|| raw.strip_prefix("filesystem::"))
        .unwrap_or(&raw)
        .to_string();
    let raw = raw.strip_prefix("\\\\?\\").unwrap_or(&raw).to_string();
    let wildcard = raw.ends_with("\\*") || raw.ends_with("\\*.*");
    let base = raw
        .trim_end_matches("*.*")
        .trim_end_matches('*')
        .trim_end_matches('\\')
        .to_string();
    let is_drive =
        (base.len() == 2 && base.ends_with(':') && base.as_bytes()[0].is_ascii_alphabetic())
            || base.is_empty();
    if is_drive {
        return Some(if wildcard {
            "recursive deletion of a drive's contents"
        } else {
            "recursive deletion of a drive root"
        });
    }
    let hive = base.trim_start_matches("registry::").trim_end_matches(':');
    const HIVES: &[&str] = &[
        "hklm",
        "hkcu",
        "hkcr",
        "hku",
        "hkcc",
        "hkey_local_machine",
        "hkey_current_user",
        "hkey_classes_root",
        "hkey_users",
        "hkey_current_config",
    ];
    let mut parts = hive.split('\\').filter(|p| !p.is_empty());
    if let Some(first) = parts.next() {
        let first = first.trim_end_matches(':');
        let rest: Vec<&str> = parts.collect();
        if HIVES.contains(&first)
            && (rest.is_empty() || (rest.len() == 1 && matches!(rest[0], "software" | "system")))
        {
            return Some("recursive deletion of a registry hive");
        }
    }
    let home = dirs::home_dir()
        .map(|h| {
            h.display()
                .to_string()
                .to_ascii_lowercase()
                .replace('/', "\\")
        })
        .unwrap_or_default();
    if base == "~" || (!home.is_empty() && base == home.trim_end_matches('\\')) {
        return Some("recursive deletion of the user profile");
    }
    let system = std::env::var("SystemRoot")
        .unwrap_or_else(|_| "C:\\Windows".to_string())
        .to_ascii_lowercase();
    let protected = [
        system.as_str(),
        "c:\\windows",
        "c:\\users",
        "c:\\program files",
        "c:\\program files (x86)",
        "c:\\programdata",
    ];
    if protected.contains(&base.as_str()) {
        return Some("recursive deletion of a Windows system directory");
    }
    None
}

// ===========================================================================
// Command facts
// ===========================================================================

/// Cmdlets whose parameters name paths they write, by parameter.
const WRITE_PARAMS: &[(&str, &[&str])] = &[
    ("out-file", &["filepath", "literalpath"]),
    ("set-content", &["path", "literalpath"]),
    ("add-content", &["path", "literalpath"]),
    ("clear-content", &["path", "literalpath"]),
    ("set-item", &["path", "literalpath"]),
    ("copy-item", &["destination"]),
    ("move-item", &["destination"]),
    ("export-csv", &["path", "literalpath"]),
    ("export-clixml", &["path", "literalpath"]),
    ("tee-object", &["filepath", "literalpath"]),
    ("expand-archive", &["destinationpath"]),
    ("compress-archive", &["destinationpath"]),
    ("invoke-webrequest", &["outfile"]),
    ("invoke-restmethod", &["outfile"]),
    ("start-bitstransfer", &["destination"]),
    (
        "start-process",
        &["redirectstandardoutput", "redirectstandarderror"],
    ),
];

/// Cmdlets whose parameters name paths they delete.
const DELETE_PARAMS: &[(&str, &[&str])] = &[
    ("remove-item", &["path", "literalpath"]),
    ("clear-item", &["path", "literalpath"]),
    ("move-item", &["path", "literalpath"]),
];

/// .NET methods that write the path in their argument at this index.
const DOTNET_WRITES: &[(&str, &str, usize)] = &[
    ("io.file", "writealltext", 0),
    ("io.file", "writeallbytes", 0),
    ("io.file", "writealllines", 0),
    ("io.file", "appendalltext", 0),
    ("io.file", "appendalllines", 0),
    ("io.file", "create", 0),
    ("io.file", "createtext", 0),
    ("io.file", "appendtext", 0),
    ("io.file", "openwrite", 0),
    ("io.file", "copy", 1),
    ("io.file", "move", 1),
    ("io.file", "replace", 1),
    ("io.directory", "move", 1),
];

/// .NET methods that delete the path in their argument at this index.
const DOTNET_DELETES: &[(&str, &str, usize)] = &[
    ("io.file", "delete", 0),
    ("io.file", "move", 0),
    ("io.directory", "delete", 0),
    ("io.directory", "move", 0),
];

fn dotnet_type_is(type_name: &str, short: &str) -> bool {
    type_name == short || type_name == format!("system.{short}")
}

/// A write or deletion operand.
#[derive(Debug, Clone)]
struct Operand {
    path: PsPath,
    spelled: String,
}

/// Paths `analysis` writes (redirects, cmdlets, .NET calls) and whether
/// some write target could not be bound.
fn write_operands(analysis: &PsAnalysis) -> (Vec<Operand>, bool) {
    let mut out = Vec::new();
    let mut uncertain = false;
    for redirect in &analysis.redirects {
        if !redirect.shape.writes_file() {
            continue;
        }
        if let Some(word) = &redirect.target {
            out.push(Operand {
                path: ps_path(word),
                spelled: word.text.clone(),
            });
        }
    }
    for command in &analysis.commands {
        let Some(name) = command.canonical() else {
            continue;
        };
        let params = WRITE_PARAMS
            .iter()
            .find(|(cmdlet, _)| *cmdlet == name)
            .map(|(_, params)| *params);
        let new_item = name == "new-item";
        let rename = name == "rename-item";
        if params.is_none() && !new_item && !rename {
            continue;
        }
        let Some(spec) = spec_for(name) else {
            continue;
        };
        let binding = bind(command, spec);
        uncertain |= binding.uncertain;
        if rename {
            // The renamed item lands next to the source.
            let new_name: Vec<&Word> = binding.get("newname").collect();
            let sources: Vec<&Word> = binding
                .get("path")
                .chain(binding.get("literalpath"))
                .collect();
            if sources.is_empty() && !command.piped {
                uncertain = true;
            }
            for source in sources {
                for name in &new_name {
                    let joined = if source.literal && name.literal {
                        let parent = Path::new(&host_separators(&source.text))
                            .parent()
                            .map(|p| p.to_path_buf())
                            .unwrap_or_default();
                        Word::literal(parent.join(&name.text).display().to_string())
                    } else {
                        Word::dynamic(format!("{}/{}", source.text, name.text))
                    };
                    out.push(Operand {
                        path: ps_path(&joined),
                        spelled: joined.text.clone(),
                    });
                }
            }
            continue;
        }
        if new_item {
            let item_type = binding
                .get("itemtype")
                .next()
                .map(|w| w.text.to_ascii_lowercase());
            let writes = binding.has("value")
                || item_type
                    .as_deref()
                    .is_none_or(|t| !matches!(t, "directory" | "d" | "dir"));
            if !writes {
                continue;
            }
            let names: Vec<&Word> = binding.get("name").collect();
            let paths: Vec<&Word> = binding.get("path").collect();
            let mut targets: Vec<Word> = Vec::new();
            match (paths.is_empty(), names.is_empty()) {
                (true, true) => uncertain = true,
                (true, false) => targets.extend(names.into_iter().cloned()),
                (false, true) => targets.extend(paths.into_iter().cloned()),
                (false, false) => {
                    for path in &paths {
                        for name in &names {
                            targets.push(if path.literal && name.literal {
                                Word::literal(
                                    Path::new(&host_separators(&path.text))
                                        .join(&name.text)
                                        .display()
                                        .to_string(),
                                )
                            } else {
                                Word::dynamic(format!("{}/{}", path.text, name.text))
                            });
                        }
                    }
                }
            }
            for word in targets {
                out.push(Operand {
                    path: ps_path(&word),
                    spelled: word.text.clone(),
                });
            }
            continue;
        }
        let params = params.unwrap_or_default();
        let mut found = false;
        for param in params {
            for word in binding.get(param) {
                found = true;
                out.push(Operand {
                    path: ps_path(word),
                    spelled: word.text.clone(),
                });
            }
        }
        // Path-by-pipeline cmdlets with no path argument write what the
        // pipeline names: not provable.
        let path_from_pipeline = command.piped
            && params
                .iter()
                .any(|p| matches!(*p, "path" | "literalpath" | "filepath"));
        if !found && path_from_pipeline {
            uncertain = true;
        }
        if !found && !command.piped && params.contains(&"path") && name != "start-process" {
            uncertain = true;
        }
    }
    for call in &analysis.calls {
        for (type_name, method, index) in DOTNET_WRITES {
            if call.method == *method && dotnet_type_is(&call.type_name, type_name) {
                match call.args.get(*index) {
                    Some(word) => out.push(Operand {
                        path: ps_path(word),
                        spelled: word.text.clone(),
                    }),
                    None => uncertain = true,
                }
            }
        }
    }
    (out, uncertain)
}

/// Paths `analysis` deletes and whether some deletion could not be bound.
fn delete_operands(analysis: &PsAnalysis) -> (Vec<Operand>, bool) {
    let mut out = Vec::new();
    let mut uncertain = false;
    for command in &analysis.commands {
        let Some(name) = command.canonical() else {
            continue;
        };
        let Some((_, params)) = DELETE_PARAMS.iter().find(|(cmdlet, _)| *cmdlet == name) else {
            continue;
        };
        let Some(spec) = spec_for(name) else {
            continue;
        };
        let binding = bind(command, spec);
        uncertain |= binding.uncertain;
        let mut found = false;
        for param in *params {
            for word in binding.get(param) {
                found = true;
                out.push(Operand {
                    path: ps_path(word),
                    spelled: word.text.clone(),
                });
            }
        }
        if !found {
            uncertain = true;
        }
    }
    for call in &analysis.calls {
        for (type_name, method, index) in DOTNET_DELETES {
            if call.method == *method && dotnet_type_is(&call.type_name, type_name) {
                match call.args.get(*index) {
                    Some(word) => out.push(Operand {
                        path: ps_path(word),
                        spelled: word.text.clone(),
                    }),
                    None => uncertain = true,
                }
            }
        }
    }
    (out, uncertain)
}

/// Nested interpreters and script hosts (lowercase, no extension).
const NESTED_INTERPRETERS: &[&str] = &[
    "cmd",
    "powershell",
    "pwsh",
    "wsl",
    "bash",
    "sh",
    "zsh",
    "wscript",
    "cscript",
    "mshta",
];

/// Dynamic-code cmdlets.
const DYNAMIC_CMDLETS: &[&str] = &[
    "invoke-expression",
    "invoke-history",
    "set-alias",
    "new-alias",
];

/// Persistence cmdlets and programs (run code after the command ends).
const PERSISTENCE_COMMANDS: &[&str] = &[
    "register-scheduledtask",
    "set-scheduledtask",
    "schtasks",
    "new-service",
    "register-wmievent",
    "set-wmiinstance",
];

/// Registry locations that run programs at logon.
const RUN_KEY_MARKERS: &[&str] = &[
    "currentversion\\run",
    "currentversion/run",
    "currentversion\\policies\\explorer\\run",
    "currentversion\\winlogon",
];

// ===========================================================================
// Classification
// ===========================================================================

fn classify(command: &str, edition: PsEdition, analysis: &PsAnalysis) -> CommandClassification {
    let ast_available = analysis.ast_available;
    let redirects = ast_available.then(|| redirect_analysis(analysis));
    let block = |reason: String| CommandClassification {
        verdict: SecurityVerdict::Block(reason),
        ast_available,
        warnings: Vec::new(),
        redirects: redirects.clone(),
        unreadable_command_name: analysis.unreadable_command_name,
    };
    // The POSIX catastrophic patterns hold for PowerShell text too (`rm`
    // is `Remove-Item`; a nested `bash -c 'rm -rf /'` still matches).
    if let Some(reason) = bash_security::check_dangerous(command) {
        return block(reason.to_string());
    }
    if let Some(reason) = block_reason(analysis) {
        return block(reason);
    }
    let mut warnings: Vec<ClassifiedWarning> = Vec::new();
    let mut warn = |kind: WarningKind, message: &str| {
        if !warnings.iter().any(|w| w.message == message) {
            warnings.push(ClassifiedWarning {
                kind,
                message: message.to_string(),
            });
        }
    };
    if !ast_available {
        warn(
            WarningKind::Other,
            "[security notice] PowerShell command could not be fully parsed",
        );
    }
    if command
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        warn(
            WarningKind::Other,
            "[security notice] Command contains control characters",
        );
    }
    if command.chars().any(|c| {
        matches!(
            c,
            '\u{2013}' | '\u{2014}' | '\u{2015}' | '\u{2018}'..='\u{201E}'
        )
    }) {
        warn(
            WarningKind::Other,
            "[security notice] Command contains Unicode dashes or quotes, which PowerShell treats as parameter markers and quotes",
        );
    }
    // `#requires` is read before the script runs (module loads, elevation
    // with `-RunAsAdministrator`, edition checks) and the analysis does not
    // model it: the script is not understood.
    if command.lines().any(|line| {
        line.trim_start()
            .get(..9)
            .is_some_and(|head| head.eq_ignore_ascii_case("#requires"))
    }) {
        warn(
            WarningKind::Other,
            "[security notice] Script uses #requires, which loads modules or demands elevation before it runs",
        );
    }
    for redirect in &analysis.redirects {
        if redirect.shape != RedirectShape::FdDup {
            warn(
                WarningKind::Redirection,
                "[security notice] Command contains output redirection (>) which could write to arbitrary files",
            );
        }
    }
    for command in &analysis.commands {
        if let CommandName::Dynamic(_) = command.name {
            warn(
                WarningKind::Other,
                "[security notice] Command runs a command whose name is computed at run time",
            );
        }
        if command.stop_parsing {
            warn(
                WarningKind::Other,
                "[security notice] Command uses the stop-parsing token (--%), which passes text unanalyzed",
            );
        }
        if command.elements.iter().any(|e| matches!(e, Element::Splat)) {
            warn(
                WarningKind::Other,
                "[security notice] Command passes splatted parameters (@name) the analysis cannot see",
            );
        }
        let Some(name) = command.canonical() else {
            continue;
        };
        if DYNAMIC_CMDLETS.contains(&name) || name == "add-type" {
            warn(
                WarningKind::Other,
                "[security notice] Command runs dynamically constructed code (Invoke-Expression, Add-Type, aliases, history)",
            );
        }
        if NESTED_INTERPRETERS.contains(&name) {
            warn(
                WarningKind::Other,
                "[security notice] Command starts another shell or script host, whose commands are not analyzed",
            );
        }
        if matches!(name, "runas" | "sudo" | "gsudo") || elevates(command) {
            warn(
                WarningKind::Other,
                "[security notice] Command requests elevation (administrator rights)",
            );
        }
        let lowered: Vec<String> = command
            .words()
            .map(|w| w.text.to_ascii_lowercase().replace('/', "\\"))
            .collect();
        let persistent_service = name == "sc"
            && edition == PsEdition::Core
            && lowered
                .first()
                .is_some_and(|w| matches!(w.as_str(), "create" | "config"));
        let run_key = matches!(
            name,
            "set-itemproperty" | "new-itemproperty" | "new-item" | "set-item" | "reg" | "copy-item"
        ) && lowered
            .iter()
            .any(|w| RUN_KEY_MARKERS.iter().any(|m| w.contains(m)));
        if PERSISTENCE_COMMANDS.contains(&name) || persistent_service || run_key {
            warn(
                WarningKind::Other,
                "[security notice] Command installs something that runs later (scheduled task, service, or logon entry)",
            );
        }
        if matches!(name, "set-mppreference" | "add-mppreference") {
            warn(
                WarningKind::Other,
                "[security notice] Command changes antivirus settings",
            );
        }
    }
    for call in &analysis.calls {
        let dynamic_code = (call.type_name.ends_with("scriptblock") && call.method == "create")
            || (call.type_name.contains("reflection.assembly") && call.method.starts_with("load"))
            || call.method == "invokescript"
            || call.method == "newscriptblock";
        if dynamic_code {
            warn(
                WarningKind::Other,
                "[security notice] Command runs dynamically constructed code (Invoke-Expression, Add-Type, aliases, history)",
            );
        }
    }
    let (_, write_uncertain) = write_operands(analysis);
    let (_, delete_uncertain) = delete_operands(analysis);
    if write_uncertain || delete_uncertain {
        warn(
            WarningKind::Contained,
            "[security notice] Command writes or deletes paths the analysis could not determine",
        );
    }
    let messages: Vec<&str> = warnings.iter().map(|w| w.message.as_str()).collect();
    let verdict = match bash_security::merged_warning(&messages) {
        Some(message) => SecurityVerdict::Warn(message),
        None => SecurityVerdict::Allow,
    };
    CommandClassification {
        verdict,
        ast_available,
        warnings,
        redirects,
        unreadable_command_name: analysis.unreadable_command_name,
    }
}

/// `Start-Process -Verb RunAs` (or a computed verb).
fn elevates(command: &PsCommand) -> bool {
    if !command.is(&["start-process"]) {
        return false;
    }
    let Some(spec) = spec_for("start-process") else {
        return false;
    };
    bind(command, spec)
        .get("verb")
        .any(|verb| !verb.literal || verb.text.eq_ignore_ascii_case("runas"))
}

/// The INV-1 catastrophic set, restated for Windows.
fn block_reason(analysis: &PsAnalysis) -> Option<String> {
    for command in &analysis.commands {
        let Some(name) = command.canonical() else {
            continue;
        };
        let words: Vec<String> = command
            .words()
            .map(|w| w.text.to_ascii_lowercase())
            .collect();
        let has = |word: &str| words.iter().any(|w| w == word);
        match name {
            "format-volume" | "clear-disk" | "initialize-disk" | "remove-partition"
            | "diskpart" => {
                return Some("Blocked: disk formatting or partition destruction".to_string());
            }
            "format" if command.words().next().is_some() => {
                return Some("Blocked: disk formatting or partition destruction".to_string());
            }
            "vssadmin" | "wbadmin" if has("delete") => {
                return Some("Blocked: deletion of system backups".to_string());
            }
            "wmic" if has("shadowcopy") && has("delete") => {
                return Some("Blocked: deletion of system backups".to_string());
            }
            "stop-computer" | "restart-computer" | "shutdown" => {
                return Some("Blocked: shutdown or restart".to_string());
            }
            "reg" if has("delete") => {
                let key = command
                    .words()
                    .skip_while(|w| !w.text.eq_ignore_ascii_case("delete"))
                    .nth(1);
                if let Some(key) = key
                    && let Some(reason) =
                        catastrophic_root(&Word::literal(format!("{}:", key.text)))
                            .or_else(|| catastrophic_root(key))
                    && reason.contains("registry")
                {
                    return Some(format!("Blocked: {reason}"));
                }
            }
            "remove-item" => {
                let Some(spec) = spec_for(name) else {
                    continue;
                };
                let binding = bind(command, spec);
                let recurse = binding.switch("recurse");
                for word in binding.get("path").chain(binding.get("literalpath")) {
                    if let Some(reason) = catastrophic_root(word)
                        && (recurse || reason.contains("registry"))
                    {
                        return Some(format!("Blocked: {reason}"));
                    }
                }
            }
            _ => {}
        }
    }
    let (writes, _) = write_operands(analysis);
    if let Some(device) = writes.iter().find_map(|w| match &w.path {
        PsPath::Device(name) => Some(name.clone()),
        _ => None,
    }) {
        return Some(format!(
            "Blocked: direct write to a raw device (\\\\.\\{device})"
        ));
    }
    None
}

/// The redirect structure in the bash analyzer's terms, so absorption
/// (ADR 09 §1) runs the same predicate for both dialects.
fn redirect_analysis(analysis: &PsAnalysis) -> RedirectAnalysis {
    let redirects = analysis
        .redirects
        .iter()
        .map(|redirect| {
            let target = redirect.target.as_ref().map(ps_path);
            match (redirect.shape, target) {
                (RedirectShape::FdDup, _) | (_, Some(PsPath::Null)) => Redirect {
                    shape: RedirectShape::FdDup,
                    target: None,
                },
                (shape, Some(PsPath::File(path))) => Redirect {
                    shape,
                    target: Some(RedirectTarget::Literal(path)),
                },
                (shape, Some(_)) => Redirect {
                    shape,
                    target: Some(RedirectTarget::Unresolvable),
                },
                (shape, None) => Redirect {
                    shape,
                    target: None,
                },
            }
        })
        .collect();
    RedirectAnalysis {
        redirects,
        heredoc_bodies: Vec::new(),
        stray_operator: false,
        unattributed_newline: false,
    }
}

// ===========================================================================
// Entry points (the parity contract of ADR 11 Decision 4)
// ===========================================================================

/// Classify a PowerShell command (memoized, dialect-tagged).
pub fn classify_command(command: &str, edition: PsEdition) -> CommandClassification {
    analysis(command, edition).classification.clone()
}

/// Check every write target against `path_policy::check_write`, relative
/// targets against every directory in `cwds`.
pub fn check_write_targets(
    command: &str,
    edition: PsEdition,
    cwds: &[PathBuf],
) -> Result<(), String> {
    let analysis = analysis(command, edition);
    let (targets, _) = write_operands(&analysis);
    for target in targets {
        match target.path {
            PsPath::File(path) => {
                if bash_security::is_relative_target(&path) && !cwds.is_empty() {
                    for cwd in cwds {
                        let resolved = bash_security::resolve_target(&path, cwd.to_str());
                        path_policy::check_write(&resolved, None)?;
                    }
                } else {
                    path_policy::check_write(&bash_security::resolve_target(&path, None), None)?;
                }
            }
            PsPath::Device(name) => {
                return Err(format!("Write blocked: raw device (\\\\.\\{name})"));
            }
            PsPath::Null | PsPath::NonFile | PsPath::Unprovable(_) => {}
        }
    }
    Ok(())
}

/// The first write target that hits a write ask-tier group.
pub fn write_ask_target(
    command: &str,
    edition: PsEdition,
    cwd: Option<&str>,
) -> Option<WriteBlock> {
    let analysis = analysis(command, edition);
    let (targets, _) = write_operands(&analysis);
    let classifier = path_policy::ReadClassifier::new();
    targets.iter().find_map(|target| match &target.path {
        PsPath::File(path) => classifier.classify_write(&bash_security::resolve_target(path, cwd)),
        _ => None,
    })
}

/// Deletion operands as spelled.
pub fn extract_deletion_targets(command: &str, edition: PsEdition) -> Vec<String> {
    let analysis = analysis(command, edition);
    delete_operands(&analysis)
        .0
        .into_iter()
        .filter(|operand| !matches!(operand.path, PsPath::NonFile | PsPath::Null))
        .map(|operand| operand.spelled)
        .collect()
}

/// The existing path a deletion operand would remove: the path, or for an
/// unprovable operand the directory before its first dynamic part.
fn deletion_subject(path: &PsPath, cwd: Option<&str>) -> Option<PathBuf> {
    let text = match path {
        PsPath::File(path) => path.clone(),
        PsPath::Unprovable(text) => {
            let meta = text.find(['*', '?', '[', '$', '(', '`', '~']);
            match meta {
                Some(index) => match text[..index].rfind(['/', '\\']) {
                    Some(slash) => text[..=slash].to_string(),
                    None => ".".to_string(),
                },
                None => text.clone(),
            }
        }
        PsPath::Null | PsPath::NonFile | PsPath::Device(_) => return None,
    };
    Some(bash_security::resolve_target(&text, cwd))
}

/// The first existing path outside the workspace (and `extra_roots`) a
/// deletion would remove.
pub fn outside_deletion_target(
    command: &str,
    edition: PsEdition,
    workspace: Option<&Path>,
    cwd: Option<&str>,
    extra_roots: &[PathBuf],
) -> Option<PathBuf> {
    let workspace = workspace?;
    let analysis = analysis(command, edition);
    let (targets, _) = delete_operands(&analysis);
    if targets.is_empty() {
        return None;
    }
    let cwd = cwd.or_else(|| workspace.to_str());
    let scope = WriteScope::new(workspace, extra_roots);
    for target in &targets {
        let Some(subject) = deletion_subject(&target.path, cwd) else {
            continue;
        };
        if std::fs::symlink_metadata(&subject).is_err() {
            continue;
        }
        if !scope.contains(&subject, false) {
            return Some(subject);
        }
    }
    None
}

/// Write targets that land outside the workspace and extra roots, where
/// they physically land. Unprovable targets are left out, as in bash.
pub fn outside_write_targets(
    command: &str,
    edition: PsEdition,
    workspace: Option<&Path>,
    cwd: Option<&str>,
    extra_roots: &[PathBuf],
) -> Vec<PathBuf> {
    let Some(workspace) = workspace else {
        return Vec::new();
    };
    let analysis = analysis(command, edition);
    let (targets, _) = write_operands(&analysis);
    if targets.is_empty() {
        return Vec::new();
    }
    let cwd = cwd.or_else(|| workspace.to_str());
    let scope = WriteScope::new(workspace, extra_roots);
    let mut outside = Vec::new();
    for target in &targets {
        let PsPath::File(path) = &target.path else {
            continue;
        };
        let spelled = bash_security::resolve_target(path, cwd);
        if scope.contains(&spelled, true) {
            continue;
        }
        let landed = bash_security::physical_path(&spelled, true)
            .unwrap_or_else(|| path_policy::normalize_path(&spelled));
        if !outside.contains(&landed) {
            outside.push(landed);
        }
    }
    outside
}

/// Whether the command may change the session's location: the location
/// cmdlets, code that runs in the caller's scope (dot-sourcing,
/// `Invoke-Expression`, history, modules, scripts), and any command whose
/// name is not provable. Without the AST the answer is yes.
pub fn changes_directory(command: &str, edition: PsEdition) -> bool {
    let analysis = analysis(command, edition);
    if !analysis.ast_available
        || analysis.unreadable_command_name
        || analysis.sets_process_directory
    {
        return true;
    }
    analysis.commands.iter().any(|command| {
        if command.invocation == Invocation::DotSource && command.name != CommandName::ScriptBlock {
            return true;
        }
        match &command.name {
            CommandName::Literal {
                canonical,
                native_or_script,
            } => {
                matches!(
                    canonical.as_str(),
                    "set-location"
                        | "push-location"
                        | "pop-location"
                        | "invoke-expression"
                        | "invoke-history"
                        | "import-module"
                        | "set-alias"
                        | "new-alias"
                ) || (*native_or_script
                    && (canonical.ends_with(".ps1") || canonical.ends_with(".psm1")))
            }
            CommandName::ScriptBlock => false,
            CommandName::Dynamic(_) => true,
        }
    })
}

/// The warning that still applies under `scope`: contained redirects are
/// absorbed exactly as in bash (ADR 09 §1); every other warning re-emits.
pub fn effective_warning(
    command: &str,
    edition: PsEdition,
    classification: &CommandClassification,
    scope: &AbsorbScope,
) -> Option<String> {
    let SecurityVerdict::Warn(original) = &classification.verdict else {
        return None;
    };
    let analysis = match &classification.redirects {
        Some(analysis) if scope.sandboxed && classification.ast_available => analysis,
        _ => return Some(original.clone()),
    };
    let cwd = (scope.cwd.trusted && !changes_directory(command, edition))
        .then(|| scope.cwd.as_str())
        .flatten();
    let redirects_ok = bash_security::redirects_absorbable(analysis, &scope.roots, cwd);
    // Writes and deletions the analysis cannot place stay inside the jail's
    // writable roots; a computed command name is never contained.
    let contained_ok = !classification.unreadable_command_name;
    let remaining: Vec<&str> = classification
        .warnings
        .iter()
        .filter(|warning| match warning.kind {
            WarningKind::Redirection => !redirects_ok,
            WarningKind::Contained => !contained_ok,
            WarningKind::Newline | WarningKind::Other => true,
        })
        .map(|warning| warning.message.as_str())
        .collect();
    bash_security::merged_warning(&remaining)
}

/// Remoting and probe cmdlets, with the parameters that name their host.
const REMOTING: &[(&str, &[&str])] = &[
    (
        "invoke-command",
        &[
            "computername",
            "cn",
            "connectionuri",
            "uri",
            "hostname",
            "session",
            "vmname",
            "vmid",
            "containerid",
        ],
    ),
    (
        "enter-pssession",
        &[
            "computername",
            "cn",
            "connectionuri",
            "uri",
            "hostname",
            "session",
            "vmname",
            "vmid",
            "containerid",
        ],
    ),
    (
        "new-pssession",
        &[
            "computername",
            "cn",
            "connectionuri",
            "uri",
            "hostname",
            "vmname",
            "vmid",
            "containerid",
        ],
    ),
    ("test-netconnection", &["computername", "cn"]),
    ("test-connection", &["computername", "cn", "targetname"]),
];

/// .NET methods that contact the host in their first argument.
const DOTNET_EGRESS_METHODS: &[&str] = &[
    "downloadstring",
    "downloadfile",
    "downloaddata",
    "downloadfileasync",
    "downloadstringasync",
    "downloaddataasync",
    "uploadstring",
    "uploadfile",
    "uploaddata",
    "uploadvalues",
    "openread",
    "getasync",
    "getstringasync",
    "getbytearrayasync",
    "getstreamasync",
    "postasync",
    "putasync",
    "sendasync",
];

fn host_of(word: Option<&Word>) -> Option<String> {
    let word = word.filter(|w| w.literal)?;
    crate::net_policy::url_host(&word.text).or_else(|| {
        let text = word.text.trim();
        (!text.is_empty() && !text.contains(['/', '\\', ' '])).then(|| text.to_string())
    })
}

/// Network egress of the command: web cmdlets, BITS, remoting, .NET web
/// and socket clients, and the native clients bash knows.
pub fn detect_egress(command: &str, edition: PsEdition) -> Option<String> {
    let analysis = analysis(command, edition);
    let mut found: Vec<String> = Vec::new();
    fn record(found: &mut Vec<String>, label: &str, host: Option<String>) {
        match host {
            Some(host) if crate::net_policy::is_loopback_host(&host) => {}
            Some(host) => found.push(format!("{label} -> {host}")),
            None => found.push(format!("{label} -> (unknown destination)")),
        }
    }
    for command in &analysis.commands {
        let CommandName::Literal {
            canonical,
            native_or_script,
        } = &command.name
        else {
            continue;
        };
        let name = canonical.as_str();
        match name {
            "invoke-webrequest" | "invoke-restmethod" | "start-bitstransfer" => {
                let Some(spec) = spec_for(name) else {
                    continue;
                };
                let binding = bind(command, spec);
                let param = if name == "start-bitstransfer" {
                    "source"
                } else {
                    "uri"
                };
                let hosts: Vec<Option<String>> =
                    binding.get(param).map(|w| host_of(Some(w))).collect();
                if hosts.is_empty() {
                    record(&mut found, name, None);
                }
                for host in hosts {
                    record(&mut found, name, host);
                }
            }
            _ if REMOTING.iter().any(|(cmdlet, _)| *cmdlet == name) => {
                let params = REMOTING
                    .iter()
                    .find(|(cmdlet, _)| *cmdlet == name)
                    .map_or(&[][..], |(_, params)| *params);
                let mut target: Option<Option<String>> = None;
                let mut iter = command.elements.iter().peekable();
                let mut positional: Option<&Word> = None;
                while let Some(element) = iter.next() {
                    match element {
                        Element::Param {
                            name: param, bound, ..
                        } => {
                            if params
                                .iter()
                                .any(|p| p.starts_with(param.as_str()) && !param.is_empty())
                            {
                                let value = match bound {
                                    Some(words) => words.first(),
                                    None => match iter.peek() {
                                        Some(Element::Arg(words)) => words.first(),
                                        _ => None,
                                    },
                                };
                                target = Some(host_of(value));
                            }
                        }
                        Element::Arg(words) if positional.is_none() => positional = words.first(),
                        _ => {}
                    }
                }
                // Probes and Enter/New-PSSession take the host first.
                if target.is_none() && name != "invoke-command" {
                    target = Some(host_of(positional));
                }
                if let Some(host) = target {
                    record(&mut found, name, host);
                }
            }
            "new-object" => {
                let type_name = command
                    .words()
                    .next()
                    .map(|w| w.text.to_ascii_lowercase())
                    .unwrap_or_default();
                if type_name.ends_with("sockets.tcpclient")
                    || type_name.ends_with("sockets.udpclient")
                {
                    let host = command.words().nth(1).and_then(|w| host_of(Some(w)));
                    record(&mut found, "socket", host);
                }
            }
            _ => {
                let native =
                    *native_or_script || crate::net_policy::client_egress(name, &[]).is_some();
                if !native {
                    continue;
                }
                let words = command.native_words();
                let operands: Vec<&str> = words
                    .iter()
                    .map(|w| w.as_deref().unwrap_or("$dynamic"))
                    .collect();
                if let Some(egress) = crate::net_policy::client_egress(name, &operands) {
                    found.extend(egress);
                }
            }
        }
    }
    for call in &analysis.calls {
        let creates_socket = (call.type_name.ends_with("sockets.tcpclient")
            || call.type_name.ends_with("sockets.udpclient"))
            && call.method == "new";
        let web_request = call.type_name.ends_with("webrequest") && call.method == "create";
        if DOTNET_EGRESS_METHODS.contains(&call.method.as_str()) || creates_socket || web_request {
            record(
                &mut found,
                &format!(".NET {}", call.method),
                host_of(call.args.first()),
            );
        }
    }
    found.dedup();
    (!found.is_empty()).then(|| found.join(", "))
}

/// Grant keys (without the `bash:` prefix): one per command, the cmdlet
/// canonicalized (aliases resolved, case-folded) so `gci`,
/// `get-childitem`, and `Get-ChildItem` share a key; natives keyed like
/// bash (`git push`). `None` when any command name is not provable, any
/// .NET method is called, or the parse failed: such commands are never
/// grant-coverable.
/// The words of every command in `command`, name first (canonical,
/// lowercase), for matching saved rules. `None` when any command cannot be
/// read as literal words: a dynamic name or argument, a splat, `--%`, a
/// .NET method call, or a parse failure. Script blocks contribute their
/// commands.
pub fn segment_words(command: &str, edition: PsEdition) -> Option<Vec<Vec<String>>> {
    let analysis = analysis(command, edition);
    if !analysis.ast_available || !analysis.calls.is_empty() {
        return None;
    }
    let mut segments = Vec::new();
    for command in &analysis.commands {
        match &command.name {
            CommandName::Dynamic(_) => return None,
            CommandName::ScriptBlock => continue,
            CommandName::Literal { canonical, .. } => {
                if command.stop_parsing || command.invocation != Invocation::Plain {
                    return None;
                }
                let mut words = vec![canonical.clone()];
                for word in command.native_words() {
                    words.push(word?);
                }
                segments.push(words);
            }
        }
    }
    (!segments.is_empty()).then_some(segments)
}

pub fn grant_keys(command: &str, edition: PsEdition) -> Option<Vec<String>> {
    let analysis = analysis(command, edition);
    if !analysis.ast_available || !analysis.calls.is_empty() {
        return None;
    }
    let mut keys = Vec::new();
    for command in &analysis.commands {
        match &command.name {
            CommandName::Dynamic(_) => return None,
            CommandName::ScriptBlock => continue,
            CommandName::Literal {
                canonical,
                native_or_script,
            } => {
                if command.stop_parsing
                    || command.elements.iter().any(|e| matches!(e, Element::Splat))
                {
                    return None;
                }
                if *native_or_script || !canonical.contains('-') {
                    let words = command.native_words();
                    let mut owned: Vec<String> = vec![canonical.clone()];
                    owned.extend(
                        words
                            .into_iter()
                            .map(|w| w.unwrap_or_else(|| "-$dynamic".to_string())),
                    );
                    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
                    keys.push(crate::grant_keys::segment_key(&refs)?);
                } else {
                    keys.push(canonical.clone());
                }
            }
        }
    }
    if keys.is_empty() {
        return None;
    }
    keys.sort_unstable();
    keys.dedup();
    Some(keys)
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const CORE: PsEdition = PsEdition::Core;
    const DESKTOP: PsEdition = PsEdition::Desktop;

    fn verdict(command: &str) -> SecurityVerdict {
        classify_command(command, CORE).verdict
    }

    fn blocked(command: &str) -> bool {
        matches!(verdict(command), SecurityVerdict::Block(_))
    }

    fn warned(command: &str) -> bool {
        matches!(verdict(command), SecurityVerdict::Warn(_))
    }

    // ---- parsing ------------------------------------------------------------

    #[test]
    fn plain_commands_are_allowed_and_parsed() {
        for command in [
            "Get-ChildItem -Recurse -Filter *.rs",
            "git status && cargo build",
            "$x = 1; Write-Output $x",
            "Get-Content README.md | Select-String TODO",
            "foreach ($f in Get-ChildItem) { $f.Name }",
        ] {
            let c = classify_command(command, CORE);
            assert_eq!(c.verdict, SecurityVerdict::Allow, "{command}");
            assert!(c.ast_available, "{command}");
        }
    }

    #[test]
    fn comma_lists_parse_except_a_quoted_element_before_a_bare_word() {
        for command in [
            "Remove-Item a, b",
            "Remove-Item a,'b'",
            "Remove-Item 'a', 'b'",
        ] {
            assert!(classify_command(command, CORE).ast_available, "{command}");
        }
        // A grammar gap: fails closed (unparsed), never silently allowed.
        assert!(!classify_command("Remove-Item 'a', b", CORE).ast_available);
    }

    #[test]
    fn a_parse_error_makes_the_ast_unavailable() {
        let c = classify_command("Get-ChildItem $HOME\\.ssh\\id_rsa", CORE);
        assert!(!c.ast_available);
        assert!(matches!(c.verdict, SecurityVerdict::Warn(_)));
        let c = classify_command("Write-Output (", CORE);
        assert!(!c.ast_available);
    }

    #[test]
    fn an_over_long_command_is_not_parsed() {
        let long = format!("Write-Output '{}'", "a".repeat(MAX_COMMAND_LENGTH));
        assert!(!classify_command(&long, CORE).ast_available);
    }

    #[test]
    fn aliases_resolve_per_edition() {
        assert_eq!(canonical_command("gci", CORE).0, "get-childitem");
        assert_eq!(canonical_command("Get-ChildItem", CORE).0, "get-childitem");
        assert_eq!(canonical_command("curl", DESKTOP).0, "invoke-webrequest");
        assert_eq!(canonical_command("curl", CORE), ("curl".to_string(), false));
        assert_eq!(canonical_command("sc", DESKTOP).0, "set-content");
        assert_eq!(canonical_command("sc", CORE).0, "sc");
        assert_eq!(
            canonical_command("curl.exe", DESKTOP),
            ("curl".to_string(), true)
        );
        assert_eq!(
            canonical_command("Microsoft.PowerShell.Management\\Remove-Item", CORE).0,
            "remove-item"
        );
        assert_eq!(
            canonical_command("C:\\tools\\git.exe", CORE),
            ("git".to_string(), true)
        );
    }

    #[test]
    fn parameters_bind_by_prefix_and_position() {
        let analysis = analysis("Remove-Item -Rec -Fo 'a b','c'", CORE);
        let binding = bind(&analysis.commands[0], spec_for("remove-item").unwrap());
        assert!(binding.switch("recurse"));
        assert!(binding.switch("force"));
        let paths: Vec<&str> = binding.get("path").map(|w| w.text.as_str()).collect();
        assert_eq!(paths, ["a b", "c"]);
        assert!(!binding.uncertain);

        let analysis = analysis_of("Copy-Item -Path:src -Destination out");
        let binding = bind(&analysis.commands[0], spec_for("copy-item").unwrap());
        assert_eq!(binding.get("destination").next().unwrap().text, "out");
        assert_eq!(binding.get("path").next().unwrap().text, "src");
    }

    fn analysis_of(command: &str) -> Arc<PsAnalysis> {
        analysis(command, CORE)
    }

    // ---- Block: the INV-1 set ----------------------------------------------

    #[test]
    fn catastrophic_deletions_block() {
        for command in [
            "Remove-Item -Recurse -Force C:\\",
            "Remove-Item C:\\ -Recurse",
            "rm -r -fo C:/",
            "ri -Recurse -Path C:\\*",
            "Remove-Item -LiteralPath 'C:\\Windows' -Recurse -Force",
            "Remove-Item -Recurse ~",
            "Remove-Item -Recurse $HOME",
            "Remove-Item HKLM:\\SOFTWARE -Recurse",
            "Remove-Item -Path Registry::HKEY_CURRENT_USER",
            "Get-ChildItem | Remove-Item -Recurse -Force \\",
            "rm -rf /",
            "if ($true) { Remove-Item -Recurse -Force C:\\ }",
        ] {
            assert!(blocked(command), "{command}");
        }
    }

    #[test]
    fn disk_destruction_and_shutdown_block() {
        for command in [
            "Format-Volume -DriveLetter D",
            "Get-Disk 1 | Clear-Disk -RemoveData",
            "diskpart /s script.txt",
            "vssadmin delete shadows /all /quiet",
            "Stop-Computer -Force",
            "Restart-Computer",
            "shutdown.exe /s /t 0",
            "'x' | Set-Content \\\\.\\PhysicalDrive0",
            "Write-Output x > \\\\.\\PhysicalDrive1",
            "reg delete HKLM\\SOFTWARE /f",
        ] {
            assert!(blocked(command), "{command}");
        }
    }

    #[test]
    fn ordinary_deletions_do_not_block() {
        for command in [
            "Remove-Item -Recurse -Force .\\target",
            "Remove-Item C:\\work\\tmp -Recurse",
            "Remove-Item C:\\",
            "Get-Volume",
            "Format-Table Name",
        ] {
            assert!(!blocked(command), "{command}");
        }
    }

    // ---- Warn ---------------------------------------------------------------

    #[test]
    fn dynamic_execution_and_nested_interpreters_warn() {
        for command in [
            "Invoke-Expression $code",
            "iex (Get-Content x.ps1 -Raw)",
            "[ScriptBlock]::Create($s).Invoke()",
            "Add-Type -TypeDefinition $src",
            "[Reflection.Assembly]::LoadFile('C:\\x.dll')",
            "cmd /c dir",
            "powershell -EncodedCommand AAAA",
            "pwsh -c 'ls'",
            "wsl ls",
            "bash -c 'ls'",
            "& $tool --version",
            "R`emove-Item x",
            "Set-Alias x Remove-Item",
            "r 3",
            "Start-Process notepad -Verb RunAs",
            "Register-ScheduledTask -TaskName x -Action $a",
            "schtasks /create /tn x /tr calc.exe",
            "Set-ItemProperty -Path HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Run -Name x -Value calc.exe",
            "New-Service -Name x -BinaryPathName C:\\x.exe",
            "Set-MpPreference -DisableRealtimeMonitoring $true",
            "Remove-Item @args",
            "cmd --% /c dir",
        ] {
            assert!(
                warned(command),
                "{command}: {:?}",
                classify_command(command, CORE)
            );
        }
    }

    #[test]
    fn every_output_redirection_warns_with_the_redirection_kind() {
        for command in [
            "'x' > out.txt",
            "Get-Process >> log.txt",
            "ls 2> err.txt",
            "ls *> all.txt",
        ] {
            let c = classify_command(command, CORE);
            assert!(
                c.warnings
                    .iter()
                    .any(|w| w.kind == WarningKind::Redirection),
                "{command}"
            );
        }
        // Stream merges and discards are plumbing, not writes.
        let c = classify_command("ls 2>&1 > $null", CORE);
        assert!(
            c.redirects
                .unwrap()
                .redirects
                .iter()
                .all(|r| r.shape == RedirectShape::FdDup)
        );
    }

    #[test]
    fn unbindable_write_targets_warn() {
        assert!(warned("Get-ChildItem *.log | Remove-Item"));
        assert!(warned("Set-Content -Bogus x y"));
        assert!(!warned("Set-Content -Path out.txt -Value x"));
    }

    #[test]
    fn unicode_dashes_warn() {
        assert!(warned("Remove-Item \u{2013}Recurse x"));
    }

    /// Every typographic quote and dash PowerShell reads as a quote or a
    /// parameter marker makes the script not understood, and a jail never
    /// absorbs it.
    #[test]
    fn each_typographic_quote_and_dash_is_never_understood() {
        let ws = tempfile::tempdir().unwrap();
        let jailed = AbsorbScope {
            sandboxed: true,
            roots: vec![ws.path().to_path_buf()],
            cwd: bash_security::BashCwd {
                path: Some(ws.path().to_path_buf()),
                trusted: true,
            },
        };
        for c in [
            '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2013}', '\u{2014}', '\u{2015}',
        ] {
            let command = format!("Write-Output {c}x{c}");
            let classification = classify_command(&command, PsEdition::Core);
            assert!(
                matches!(classification.verdict, SecurityVerdict::Warn(_)),
                "U+{:04X}",
                c as u32
            );
            assert!(
                effective_warning(&command, PsEdition::Core, &classification, &jailed).is_some(),
                "U+{:04X} absorbed",
                c as u32
            );
        }
    }

    #[test]
    fn requires_statements_are_never_understood() {
        for script in [
            "#requires -RunAsAdministrator\nGet-ChildItem",
            "#Requires -Modules Az\nGet-AzContext",
            "  #REQUIRES -Version 7\nGet-Date",
        ] {
            assert!(warned(script), "{script:?}");
        }
        assert!(!warned("# requires nothing, a comment\nGet-Date"));
        assert!(!warned("Get-Date # not #requires at line start"));
    }

    // ---- write and deletion targets ----------------------------------------

    fn spelled_writes(command: &str) -> Vec<String> {
        let (operands, _) = write_operands(&analysis_of(command));
        operands
            .into_iter()
            .filter_map(|o| match o.path {
                PsPath::File(p) => Some(p),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn write_targets_cover_redirects_cmdlets_and_dotnet() {
        let sep = |s: &str| host_separators(s);
        assert_eq!(spelled_writes("'x' > out.txt"), [sep("out.txt")]);
        assert_eq!(spelled_writes("ls 2> e.txt 3>&1"), [sep("e.txt")]);
        assert_eq!(spelled_writes("ls > $null"), Vec::<String>::new());
        assert_eq!(spelled_writes("ls > NUL"), Vec::<String>::new());
        assert_eq!(spelled_writes("Out-File -FilePath a.txt"), [sep("a.txt")]);
        assert_eq!(spelled_writes("Get-Date | Out-File b.txt"), [sep("b.txt")]);
        assert_eq!(spelled_writes("Set-Content c.txt hello"), [sep("c.txt")]);
        assert_eq!(spelled_writes("ac d.txt more"), Vec::<String>::new());
        assert_eq!(
            write_operands(&analysis("ac d.txt more", DESKTOP)).0.len(),
            1
        );
        assert_eq!(spelled_writes("Copy-Item a b"), [sep("b")]);
        assert_eq!(
            spelled_writes("Move-Item -Path a -Destination c:/x"),
            [sep("c:/x")]
        );
        assert_eq!(
            spelled_writes("New-Item -ItemType File n.txt"),
            [sep("n.txt")]
        );
        assert_eq!(
            spelled_writes("New-Item -ItemType Directory dir"),
            Vec::<String>::new()
        );
        assert_eq!(
            spelled_writes("New-Item -Path d -Name f.txt -Value 1"),
            [sep("d/f.txt")]
        );
        assert_eq!(
            spelled_writes("Rename-Item dir/old.txt new.txt"),
            [sep("dir/new.txt")]
        );
        assert_eq!(spelled_writes("Export-Csv -Path e.csv"), [sep("e.csv")]);
        assert_eq!(spelled_writes("ls | Tee-Object t.txt"), [sep("t.txt")]);
        assert_eq!(
            spelled_writes("Expand-Archive a.zip -DestinationPath out"),
            [sep("out")]
        );
        assert_eq!(
            spelled_writes("iwr https://x.example -OutFile dl.bin"),
            [sep("dl.bin")]
        );
        assert_eq!(
            spelled_writes("Start-BitsTransfer -Source https://x.example/f -Destination f"),
            [sep("f")]
        );
        assert_eq!(
            spelled_writes("[IO.File]::WriteAllText('w.txt', 'x')"),
            [sep("w.txt")]
        );
        assert_eq!(
            spelled_writes("[System.IO.File]::Copy('a', 'b')"),
            [sep("b")]
        );
        assert_eq!(spelled_writes("Clear-Content log.txt"), [sep("log.txt")]);
        assert_eq!(
            spelled_writes("Set-Item -Path Env:X -Value 1"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn deletion_targets_include_move_sources_and_dotnet() {
        assert_eq!(
            extract_deletion_targets("Remove-Item a,'b c'; del d", CORE),
            ["a", "b c", "d"]
        );
        assert_eq!(extract_deletion_targets("Move-Item src dst", CORE), ["src"]);
        assert_eq!(
            extract_deletion_targets("[IO.Directory]::Delete('C:\\x', $true)", CORE),
            ["C:\\x"]
        );
    }

    #[test]
    fn path_normalization_handles_windows_spellings() {
        assert_eq!(normalize_ps_path("HKLM:\\SOFTWARE"), PsPath::NonFile);
        assert_eq!(normalize_ps_path("Env:PATH"), PsPath::NonFile);
        assert_eq!(
            normalize_ps_path("\\\\.\\PhysicalDrive0"),
            PsPath::Device("physicaldrive0".into())
        );
        assert_eq!(normalize_ps_path("nul"), PsPath::Null);
        assert_eq!(
            normalize_ps_path("FileSystem::C:\\x\\y"),
            PsPath::File(host_separators("C:\\x\\y"))
        );
        assert_eq!(
            normalize_ps_path("\\\\?\\C:\\x"),
            PsPath::File(host_separators("C:\\x"))
        );
        assert_eq!(
            normalize_ps_path("\\\\?\\UNC\\srv\\share\\f"),
            PsPath::File(host_separators("\\\\srv\\share\\f"))
        );
        assert_eq!(
            normalize_ps_path("C:\\x\\notes.txt:secret"),
            PsPath::File(host_separators("C:\\x\\notes.txt"))
        );
        assert!(matches!(
            normalize_ps_path("C:\\PROGRA~1\\x"),
            PsPath::Unprovable(_)
        ));
        let home = dirs::home_dir().unwrap().display().to_string();
        assert_eq!(
            normalize_ps_path("~\\.ssh\\x"),
            PsPath::File(host_separators(&format!("{home}\\.ssh\\x")))
        );
    }

    #[test]
    fn known_variables_expand_in_strings() {
        let home = dirs::home_dir().unwrap().display().to_string();
        assert_eq!(
            spelled_writes("Set-Content \"$env:USERPROFILE\\.ssh\\id_rsa\" x"),
            [host_separators(&format!("{home}\\.ssh\\id_rsa"))]
        );
        assert_eq!(
            spelled_writes("Set-Content \"$HOME/.ssh/id_rsa\" x"),
            [host_separators(&format!("{home}/.ssh/id_rsa"))]
        );
        assert!(spelled_writes("Set-Content \"$dir\\x\" y").is_empty());
    }

    #[test]
    fn writes_to_ssh_are_never_silent() {
        // PS-5: the write blocklist refuses it.
        let home = dirs::home_dir().unwrap();
        for command in [
            "Set-Content \"$env:USERPROFILE\\.ssh\\id_rsa\" x",
            "Set-Content ~/.ssh/id_rsa x",
            "Set-Content ~\\.ssh\\id_rsa x",
        ] {
            assert!(
                check_write_targets(command, CORE, std::slice::from_ref(&home)).is_err(),
                "{command}"
            );
        }
        // Unparseable spelling: the gate prompts (Unparsed).
        assert!(
            !classify_command("Set-Content $env:USERPROFILE\\.ssh\\id_rsa x", CORE).ast_available
        );
    }

    #[test]
    fn outside_writes_and_deletions_are_reported() {
        let ws = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let victim = outside.path().join("victim.txt");
        std::fs::write(&victim, "x").unwrap();
        let ws_path = ws.path();
        let cwd = ws_path.to_str();
        let command = format!("Remove-Item '{}'", victim.display());
        assert!(outside_deletion_target(&command, CORE, Some(ws_path), cwd, &[]).is_some());
        let command = format!("Move-Item '{}' .", victim.display());
        assert!(outside_deletion_target(&command, CORE, Some(ws_path), cwd, &[]).is_some());
        assert!(
            outside_deletion_target("Remove-Item inside.txt", CORE, Some(ws_path), cwd, &[])
                .is_none()
        );
        let command = format!("'x' > '{}'", outside.path().join("new.txt").display());
        assert_eq!(
            outside_write_targets(&command, CORE, Some(ws_path), cwd, &[]).len(),
            1
        );
        assert!(
            outside_write_targets("'x' > inside.txt", CORE, Some(ws_path), cwd, &[]).is_empty()
        );
    }

    // ---- directory changes --------------------------------------------------

    #[test]
    fn directory_changes_include_caller_scope_code() {
        for command in [
            "Set-Location ..",
            "cd C:\\",
            "pushd x",
            "Pop-Location",
            ". .\\env.ps1",
            ". $script",
            "iex $code",
            "Invoke-Expression 'cd ..'",
            "Import-Module .\\m.psm1",
            ".\\build.ps1",
            "& $x",
            "[Environment]::CurrentDirectory = 'C:\\'",
            "& { Set-Location C:\\ }",
            "Get-Item (",
        ] {
            assert!(changes_directory(command, CORE), "{command}");
        }
        for command in ["Get-ChildItem", "git status", "& { ls }", "cargo build"] {
            assert!(!changes_directory(command, CORE), "{command}");
        }
    }

    // ---- absorption ---------------------------------------------------------

    #[test]
    fn redirections_are_absorbed_only_in_a_jail_with_contained_targets() {
        let ws = tempfile::tempdir().unwrap();
        let root = ws.path().to_path_buf();
        let scope = |sandboxed: bool| AbsorbScope {
            sandboxed,
            roots: vec![root.clone()],
            cwd: bash_security::BashCwd::new(None, Some(&root), false),
        };
        let command = "'x' > out.txt";
        let c = classify_command(command, CORE);
        assert!(effective_warning(command, CORE, &c, &scope(false)).is_some());
        assert!(effective_warning(command, CORE, &c, &scope(true)).is_none());
        let command = "'x' > $target";
        let c = classify_command(command, CORE);
        assert!(effective_warning(command, CORE, &c, &scope(true)).is_some());
        let command = "cd ..; 'x' > out.txt";
        let c = classify_command(command, CORE);
        assert!(effective_warning(command, CORE, &c, &scope(true)).is_some());
    }

    // ---- egress -------------------------------------------------------------

    #[test]
    fn egress_covers_cmdlets_natives_and_dotnet() {
        let e = |c: &str| detect_egress(c, CORE);
        assert_eq!(
            e("Invoke-WebRequest https://example.com/x").unwrap(),
            "invoke-webrequest -> example.com"
        );
        assert!(e("iwr -Uri https://example.com -OutFile f").is_some());
        assert!(e("irm $url").unwrap().contains("unknown destination"));
        assert!(e("curl.exe -fsSL https://x.example/install").is_some());
        assert!(e("curl https://x.example").unwrap().starts_with("curl ->"));
        assert!(
            detect_egress("curl https://x.example", DESKTOP)
                .unwrap()
                .starts_with("invoke-webrequest ->")
        );
        assert!(e("(New-Object Net.WebClient).DownloadString('https://x.example/a')").is_some());
        assert!(e("Start-BitsTransfer -Source https://x.example/f -Destination f").is_some());
        assert!(
            e("Invoke-Command -ComputerName srv01 { hostname }")
                .unwrap()
                .contains("srv01")
        );
        assert!(e("Enter-PSSession build01").unwrap().contains("build01"));
        assert!(e("ssh deploy@app.example.com uptime").is_some());
        assert_eq!(e("Invoke-WebRequest http://localhost:8080/health"), None);
        assert_eq!(e("Invoke-Command { hostname }"), None);
        assert_eq!(e("Get-ChildItem; git status"), None);
    }

    // ---- grant keys ---------------------------------------------------------

    #[test]
    fn grant_keys_are_canonical() {
        let k = |c: &str| grant_keys(c, CORE);
        assert_eq!(k("gci"), Some(vec!["get-childitem".to_string()]));
        assert_eq!(k("get-childitem -Recurse"), k("Get-ChildItem"));
        assert_eq!(
            k("GCI | Select-Object Name"),
            Some(vec!["get-childitem".into(), "select-object".into()])
        );
        assert_eq!(k("git status"), Some(vec!["git status".to_string()]));
        assert_eq!(k("git.exe push origin"), Some(vec!["git push".to_string()]));
        assert_eq!(k("git $sub"), None);
        assert_eq!(k("& $x"), None);
        assert_eq!(k("[IO.File]::Delete('x')"), None);
        assert_eq!(k("Get-ChildItem; [IO.File]::Delete('x')"), None);
        assert_eq!(k("Get-Item ("), None);
        assert_eq!(
            k("cargo build && cargo test"),
            Some(vec!["cargo build".into(), "cargo test".into()])
        );
    }

    /// PowerShell's own parser as an oracle (`windows11`, `--ignored`):
    /// whenever our analysis reports a parsed script, PowerShell parses it
    /// without errors too.
    #[cfg(windows)]
    #[test]
    #[ignore]
    fn powershell_parser_agrees_on_parsed_scripts() {
        let scripts = [
            "Get-ChildItem -Recurse | Where-Object { $_.Length -gt 1kb }",
            "$x = 1; if ($x -eq 1) { 'one' } else { 'other' }",
            "Set-Content -Path out.txt -Value 'x'",
            "& 'C:\\Program Files\\Git\\cmd\\git.exe' status",
            "Get-Process | Sort-Object CPU -Descending | Select-Object -First 5",
            "@'\nhere\n'@ | Out-File notes.txt",
            "foreach ($f in Get-ChildItem *.txt) { $f.Name }",
        ];
        let program = crate::shell_resolver::platform_shell(false)
            .and_then(|profile| match profile {
                crate::shell_resolver::ShellProfile::PowerShell { program, .. } => Some(program),
                _ => None,
            })
            .expect("PowerShell");
        for script in scripts {
            let ours = classify_command(script, crate::shell_resolver::edition_of(&program));
            if !ours.ast_available {
                continue;
            }
            let probe = "$e = $null; [void][System.Management.Automation.Language.Parser]::\
                 ParseInput([Console]::In.ReadToEnd(), [ref]$null, [ref]$e); $e.Count";
            let mut child = std::process::Command::new(&program)
                .args([
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    probe,
                ])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            use std::io::Write;
            child
                .stdin
                .take()
                .unwrap()
                .write_all(script.as_bytes())
                .unwrap();
            let output = child.wait_with_output().unwrap();
            let errors = String::from_utf8_lossy(&output.stdout).trim().to_string();
            assert_eq!(errors, "0", "{script}");
        }
    }
}
