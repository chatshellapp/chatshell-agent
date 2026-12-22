//! Mermaid's configuration from the app's visual palette, for the mobile
//! apps (a port of desktop `src/lib/mermaid-theme.ts`): diagrams use the
//! colors of OpenUI charts and SVG figures, in the same order (cyan, pink,
//! purple, amber, green, indigo), in light and dark mode.
//!
//! Mermaid's `base` theme derives shades from these variables, which must be
//! hex colors. Boxes get a light tint of a palette color with a
//! full-strength border, so labels in the foreground color stay readable.

use serde_json::{Map, Value, json};

use crate::svg_figure::SvgPalette;

const TINT_LIGHT: f64 = 0.14;
const TINT_DARK: f64 = 0.24;

const LIGHT_SERIES: [&str; 6] = [
    "#0097a7", "#d81b60", "#8e24aa", "#ef6c00", "#388e3c", "#3f51b5",
];
const DARK_SERIES: [&str; 6] = [
    "#00e5ff", "#ff4081", "#e040fb", "#ffca28", "#66bb6a", "#8c9eff",
];

/// Diagram types laid out at their natural size; the chat scales them down.
const DIAGRAMS: [&str; 18] = [
    "flowchart",
    "sequence",
    "gantt",
    "journey",
    "timeline",
    "class",
    "state",
    "er",
    "pie",
    "quadrantChart",
    "xyChart",
    "requirement",
    "architecture",
    "gitGraph",
    "c4",
    "sankey",
    "block",
    "packet",
];

/// `color` mixed over `background`, `amount` of the way (both `#rrggbb`).
pub fn mix(color: &str, background: &str, amount: f64) -> String {
    let top = channels(color);
    let bottom = channels(background);
    let mut out = String::from("#");
    for at in 0..3 {
        let value = (bottom[at] as f64 + (top[at] as f64 - bottom[at] as f64) * amount).round();
        out.push_str(&format!("{:02x}", value.clamp(0.0, 255.0) as u8));
    }
    out
}

fn channels(hex: &str) -> [u8; 3] {
    let digits: String = hex.trim_start_matches('#').chars().take(6).collect();
    let value = u32::from_str_radix(&digits, 16).unwrap_or(0x80_80_80);
    [(value >> 16) as u8, (value >> 8) as u8, value as u8]
}

/// Mermaid `themeVariables` for the `base` theme, drawn over `background`.
pub fn theme_variables(palette: &SvgPalette, background: &str, font_family: &str) -> Value {
    let fallback = if palette.is_dark {
        DARK_SERIES
    } else {
        LIGHT_SERIES
    };
    let series: Vec<String> = if palette.series.len() == 6 {
        palette.series.clone()
    } else {
        fallback.iter().map(|c| c.to_string()).collect()
    };
    let amount = if palette.is_dark {
        TINT_DARK
    } else {
        TINT_LIGHT
    };
    let tint = |at: usize| mix(&series[at % series.len()], background, amount);
    let s = |at: usize| series[at % series.len()].clone();
    let fg = palette.fg.as_str();
    let muted = palette.muted.as_str();
    // Pie slices and chart marks are full-strength, so their labels need the
    // background color: dark shades on white, bright accents on dark.
    let on_series = background;

    let mut map = Map::new();
    let mut put = |key: &str, value: Value| {
        map.insert(key.to_string(), value);
    };
    put("darkMode", palette.is_dark.into());
    put("background", background.into());
    put("fontFamily", font_family.into());
    put("textColor", fg.into());
    put("titleColor", fg.into());
    put("lineColor", muted.into());
    // Flowchart, class, state, ER: boxes in tints, cyan first.
    put("primaryColor", tint(0).into());
    put("primaryBorderColor", s(0).into());
    put("primaryTextColor", fg.into());
    put("secondaryColor", tint(1).into());
    put("secondaryBorderColor", s(1).into());
    put("secondaryTextColor", fg.into());
    put("tertiaryColor", tint(2).into());
    put("tertiaryBorderColor", s(2).into());
    put("tertiaryTextColor", fg.into());
    put("mainBkg", tint(0).into());
    put("nodeBorder", s(0).into());
    put("nodeTextColor", fg.into());
    put("clusterBkg", palette.surface.as_str().into());
    put("clusterBorder", palette.border.as_str().into());
    put("edgeLabelBackground", background.into());
    // Notes (sequence, state): amber, the fourth color.
    put("noteBkgColor", tint(3).into());
    put("noteBorderColor", s(3).into());
    put("noteTextColor", fg.into());
    // Sequence diagrams.
    put("actorBkg", tint(0).into());
    put("actorBorder", s(0).into());
    put("actorTextColor", fg.into());
    put("actorLineColor", muted.into());
    put("signalColor", fg.into());
    put("signalTextColor", fg.into());
    put("labelBoxBkgColor", tint(0).into());
    put("labelBoxBorderColor", s(0).into());
    put("labelTextColor", fg.into());
    put("loopTextColor", fg.into());
    put("activationBkgColor", tint(1).into());
    put("activationBorderColor", s(1).into());
    put("sequenceNumberColor", on_series.into());
    // Pie charts: the full palette in order.
    put("pieStrokeColor", background.into());
    put("pieOuterStrokeColor", palette.border.as_str().into());
    put("pieSectionTextColor", on_series.into());
    put("pieTitleTextColor", fg.into());
    put("pieLegendTextColor", fg.into());
    // Gantt.
    put("sectionBkgColor", tint(0).into());
    put("altSectionBkgColor", background.into());
    put("sectionBkgColor2", tint(1).into());
    put("taskBkgColor", s(0).into());
    put("taskBorderColor", s(0).into());
    put("taskTextColor", on_series.into());
    put("taskTextLightColor", on_series.into());
    put("taskTextOutsideColor", fg.into());
    put("activeTaskBkgColor", s(1).into());
    put("activeTaskBorderColor", s(1).into());
    put("doneTaskBkgColor", muted.into());
    put("doneTaskBorderColor", muted.into());
    put("critBkgColor", s(2).into());
    put("critBorderColor", s(2).into());
    put("gridColor", palette.border.as_str().into());
    put("todayLineColor", s(1).into());
    // xychart-beta.
    put(
        "xyChart",
        json!({
            "backgroundColor": background,
            "titleColor": fg,
            "xAxisLabelColor": fg,
            "xAxisTitleColor": fg,
            "xAxisTickColor": muted,
            "xAxisLineColor": muted,
            "yAxisLabelColor": fg,
            "yAxisTitleColor": fg,
            "yAxisTickColor": muted,
            "yAxisLineColor": muted,
            "plotColorPalette": series.join(","),
        }),
    );
    // Pie slices, git branches, and the section scales of mindmap, timeline,
    // and journey diagrams: the palette in order, repeated.
    for at in 0..12 {
        put(&format!("pie{}", at + 1), s(at).into());
        put(&format!("cScale{at}"), tint(at).into());
        put(&format!("cScaleLabel{at}"), fg.into());
        put(&format!("cScalePeer{at}"), s(at).into());
    }
    for at in 0..8 {
        put(&format!("git{at}"), s(at).into());
        put(&format!("gitBranchLabel{at}"), on_series.into());
        put(&format!("fillType{at}"), tint(at).into());
    }
    Value::Object(map)
}

/// The whole `mermaid.initialize` configuration. `strict` escapes labels
/// and disables click callbacks: the source is model output, so it is
/// untrusted. Diagrams keep their natural size; the chat scales them down.
pub fn config(palette: &SvgPalette, background: &str, font_family: &str) -> Value {
    let mut config = Map::new();
    config.insert("startOnLoad".into(), false.into());
    config.insert("theme".into(), "base".into());
    config.insert("securityLevel".into(), "strict".into());
    config.insert("fontFamily".into(), font_family.into());
    config.insert(
        "themeVariables".into(),
        theme_variables(palette, background, font_family),
    );
    for diagram in DIAGRAMS {
        config.insert(diagram.into(), json!({ "useMaxWidth": false }));
    }
    config.insert(
        "mindmap".into(),
        json!({ "useMaxWidth": false, "padding": 10 }),
    );
    Value::Object(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn palette(is_dark: bool) -> SvgPalette {
        SvgPalette {
            fg: "#111111".into(),
            muted: "#777777".into(),
            border: "#dddddd".into(),
            surface: "#f4f4f4".into(),
            accent: "#2563eb".into(),
            success: "#16a34a".into(),
            warning: "#d97706".into(),
            error: "#dc2626".into(),
            series: vec![],
            is_dark,
        }
    }

    #[test]
    fn mix_blends_channels() {
        assert_eq!(mix("#000000", "#ffffff", 0.0), "#ffffff");
        assert_eq!(mix("#000000", "#ffffff", 1.0), "#000000");
        assert_eq!(mix("#0097a7", "#ffffff", 0.14), "#dbf0f3");
    }

    #[test]
    fn boxes_are_tinted_and_bordered_with_the_palette() {
        let light = config(&palette(false), "#ffffff", "system-ui");
        let vars = &light["themeVariables"];
        assert_eq!(light["securityLevel"], "strict");
        assert_eq!(light["theme"], "base");
        assert_eq!(light["flowchart"]["useMaxWidth"], false);
        assert_eq!(light["mindmap"]["padding"], 10);
        assert_eq!(vars["primaryBorderColor"], "#0097a7");
        assert_eq!(vars["primaryColor"], mix("#0097a7", "#ffffff", TINT_LIGHT));
        assert_eq!(vars["pie12"], "#3f51b5");
        assert_eq!(vars["git7"], "#d81b60");
        assert_eq!(vars["xyChart"]["plotColorPalette"], LIGHT_SERIES.join(","));

        let dark = theme_variables(&palette(true), "#1c1c1e", "system-ui");
        assert_eq!(dark["darkMode"], true);
        assert_eq!(dark["primaryBorderColor"], "#00e5ff");
        assert_eq!(dark["primaryColor"], mix("#00e5ff", "#1c1c1e", TINT_DARK));
    }
}
