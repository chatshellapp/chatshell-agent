//! Visual output: SVG figures, visual-output prompt, OpenUI blocks, math.

use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// SVG figures (core `svg_figure`)
// ---------------------------------------------------------------------------

/// Theme colors a figure's `var(--name)` tokens resolve to.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SvgPalette {
    pub fg: String,
    pub muted: String,
    pub border: String,
    pub surface: String,
    pub accent: String,
    pub success: String,
    pub warning: String,
    pub error: String,
    /// Six series colors (`#rrggbb`) for `--c1`..`--c6`, in order, so figures
    /// match the host's charts; empty to derive them from `accent`.
    pub series: Vec<String>,
    pub is_dark: bool,
}

impl From<SvgPalette> for core::svg_figure::SvgPalette {
    fn from(value: SvgPalette) -> Self {
        Self {
            fg: value.fg,
            muted: value.muted,
            border: value.border,
            surface: value.surface,
            accent: value.accent,
            success: value.success,
            warning: value.warning,
            error: value.error,
            series: value.series,
            is_dark: value.is_dark,
        }
    }
}

/// How `prepare_svg_figure` treats its input.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct SvgPrepareOptions {
    /// The fence is still streaming: repair the truncated tail first.
    pub streaming: bool,
    /// Remove SMIL and CSS animation (reduced motion, or paused).
    pub strip_animation: bool,
}

/// A sanitized, themed, well-formed figure.
#[derive(Debug, Clone, uniffi::Record)]
pub struct PreparedSvg {
    pub svg: String,
    pub width: f64,
    pub height: f64,
    pub animated: bool,
    pub removed: u32,
}

/// Why a figure could not be prepared.
#[derive(Debug, Clone, thiserror::Error, uniffi::Error)]
pub enum SvgFigureError {
    #[error("SVG root tag is incomplete")]
    Incomplete,
    #[error("Invalid SVG: {message}")]
    Parse { message: String },
    #[error("Root element is not <svg>")]
    NoRoot,
    #[error("SVG exceeds size limits")]
    TooLarge,
    #[error("SVG has nothing to draw")]
    Empty,
}

impl From<core::svg_figure::SvgFigureError> for SvgFigureError {
    fn from(value: core::svg_figure::SvgFigureError) -> Self {
        use core::svg_figure::SvgFigureError as E;
        match value {
            E::Incomplete => Self::Incomplete,
            E::Parse(message) => Self::Parse { message },
            E::NoRoot => Self::NoRoot,
            E::TooLarge => Self::TooLarge,
            E::Empty => Self::Empty,
        }
    }
}

/// The `mermaid.initialize` configuration (JSON) for diagrams drawn over
/// `background` (`#rrggbb`) in the colors of `palette`, labels in
/// `font_family`: the desktop theme, shared by the mobile apps.
#[uniffi::export]
pub fn mermaid_config(palette: SvgPalette, background: String, font_family: String) -> String {
    core::mermaid_theme::config(&palette.into(), &background, &font_family).to_string()
}

/// Repair (when streaming), theme, sanitize and size a ```svg fence body.
#[uniffi::export]
pub fn prepare_svg_figure(
    source: String,
    palette: SvgPalette,
    options: SvgPrepareOptions,
) -> Result<PreparedSvg, SvgFigureError> {
    let prepared = core::svg_figure::prepare_svg_figure(
        &source,
        &palette.into(),
        &core::svg_figure::PrepareOptions {
            streaming: options.streaming,
            strip_animation: options.strip_animation,
        },
    )?;
    Ok(PreparedSvg {
        svg: prepared.svg,
        width: prepared.width,
        height: prepared.height,
        animated: prepared.animated,
        removed: prepared.removed,
    })
}

/// The visual formats a client renders inline. Mirrors
/// `chatshell_agent_core::visual_output::VisualCapabilities`.
#[derive(Debug, Clone, Copy, uniffi::Record)]
pub struct VisualCapabilities {
    /// ```svg fences render as figures (the user setting is on).
    pub svg: bool,
    /// ```mermaid fences render as diagrams.
    pub mermaid: bool,
    /// `$...$` and `$$...$$` render as math.
    pub math: bool,
    /// ```openui-lang fences render as charts and KPI cards (the client
    /// draws `parse_openui_block` output and the user setting is on).
    #[uniffi(default = false)]
    pub openui: bool,
}

impl From<VisualCapabilities> for core::visual_output::VisualCapabilities {
    fn from(value: VisualCapabilities) -> Self {
        Self {
            svg: value.svg,
            mermaid: value.mermaid,
            math: value.math,
            openui: value.openui,
        }
    }
}

/// System-prompt fragment routing content to the formats the client renders
/// (Markdown tables, math, Mermaid, SVG figures, OpenUI blocks).
#[uniffi::export]
pub fn visual_output_prompt(capabilities: VisualCapabilities) -> String {
    core::visual_output::visual_output_prompt(&capabilities.into())
}

// ---------------------------------------------------------------------------
// OpenUI blocks (core `openui`)
// ---------------------------------------------------------------------------

/// A parsed ```openui-lang block: a chart or a row of KPI cards.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum OpenUiBlock {
    Chart { chart: OpenUiChart },
    Stats { items: Vec<OpenUiStat> },
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct OpenUiChart {
    pub kind: OpenUiChartKind,
    pub title: String,
    pub labels: Vec<String>,
    pub series: Vec<OpenUiSeries>,
    pub description: Option<String>,
    /// Only a variant valid for `kind`.
    pub variant: Option<OpenUiChartVariant>,
    /// Currency code or short suffix; prose units are already dropped.
    pub unit: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum OpenUiChartKind {
    Bar,
    Line,
    Area,
    Pie,
    Radar,
    Radial,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum OpenUiChartVariant {
    Stacked,
    Horizontal,
    Donut,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct OpenUiSeries {
    pub name: String,
    pub values: Vec<f64>,
    pub total: Option<String>,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct OpenUiStat {
    pub label: String,
    pub value: String,
    pub change: Option<String>,
    pub note: Option<String>,
}

impl From<core::openui::OpenUiBlock> for OpenUiBlock {
    fn from(value: core::openui::OpenUiBlock) -> Self {
        use core::openui as o;
        match value {
            o::OpenUiBlock::Chart(chart) => Self::Chart {
                chart: OpenUiChart {
                    kind: match chart.kind {
                        o::ChartKind::Bar => OpenUiChartKind::Bar,
                        o::ChartKind::Line => OpenUiChartKind::Line,
                        o::ChartKind::Area => OpenUiChartKind::Area,
                        o::ChartKind::Pie => OpenUiChartKind::Pie,
                        o::ChartKind::Radar => OpenUiChartKind::Radar,
                        o::ChartKind::Radial => OpenUiChartKind::Radial,
                    },
                    title: chart.title,
                    labels: chart.labels,
                    series: chart
                        .series
                        .into_iter()
                        .map(|s| OpenUiSeries {
                            name: s.name,
                            values: s.values,
                            total: s.total,
                        })
                        .collect(),
                    description: chart.description,
                    variant: chart.variant.map(|v| match v {
                        o::ChartVariant::Stacked => OpenUiChartVariant::Stacked,
                        o::ChartVariant::Horizontal => OpenUiChartVariant::Horizontal,
                        o::ChartVariant::Donut => OpenUiChartVariant::Donut,
                    }),
                    unit: chart.unit,
                },
            },
            o::OpenUiBlock::Stats(items) => Self::Stats {
                items: items
                    .into_iter()
                    .map(|s| OpenUiStat {
                        label: s.label,
                        value: s.value,
                        change: s.change,
                        note: s.note,
                    })
                    .collect(),
            },
        }
    }
}

/// Parse a ```openui-lang fence body (possibly still streaming). `None`
/// when nothing is drawable yet or the program is not ChatShell's library.
#[uniffi::export]
pub fn parse_openui_block(source: String) -> Option<OpenUiBlock> {
    core::openui::parse_openui_block(&source).map(Into::into)
}

// ---------------------------------------------------------------------------
// Math (core `markdown_math`)
// ---------------------------------------------------------------------------

/// A reply's Markdown with its LaTeX math in forms the app's renderer can
/// hook: `$$` blocks become ```chatshell-math fences and inline `$…$` becomes
/// an image with a `chatshell-math:` URL. Prices and code stay as written.
#[uniffi::export]
pub fn rewrite_markdown_math(markdown: String) -> String {
    core::markdown_math::rewrite_math(&markdown)
}

/// The LaTeX a `chatshell-math:` image URL stands for; `None` for any other
/// URL.
#[uniffi::export]
pub fn markdown_math_from_url(url: String) -> Option<String> {
    core::markdown_math::math_from_url(&url)
}

// ---------------------------------------------------------------------------
// Chunks (core `markdown_chunks`)
// ---------------------------------------------------------------------------

/// Long Markdown as runs of whole top-level blocks, each drawn as its own
/// item of a lazy list; joined, they are the original text. While the text
/// streams, only the last run changes. Short text is one run.
#[uniffi::export]
pub fn split_markdown_chunks(markdown: String) -> Vec<String> {
    core::markdown_chunks::split_chunks(&markdown, core::markdown_chunks::CHUNK_TARGET_BYTES)
        .into_iter()
        .map(str::to_string)
        .collect()
}
