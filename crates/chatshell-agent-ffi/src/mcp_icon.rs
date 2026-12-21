//! MCP server icons for the phones: core resolves and caches them as
//! `data:` URLs; SVG ones are rasterized to PNG here, because neither
//! UIImage nor Android's BitmapFactory decodes SVG.

use base64::Engine;

/// Edge length of a rasterized SVG icon: icons show at 14 to 36 pt, and
/// 128 px keeps the largest sharp at 3x.
const RASTER_SIZE: u32 = 128;

/// A `data:` URL the platform image decoders accept: SVG becomes PNG,
/// everything else passes through. `None` if an SVG does not render.
pub(crate) fn platform_data_url(data_url: &str) -> Option<String> {
    let Some(payload) = data_url.strip_prefix("data:image/svg+xml;base64,") else {
        return Some(data_url.to_string());
    };
    let svg = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .ok()?;
    let svg = strip_css_color_functions(&String::from_utf8_lossy(&svg));
    let png = rasterize_svg(svg.as_bytes(), RASTER_SIZE)?;
    Some(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    ))
}

/// Drop CSS declarations whose value is a `color(...)` function (such as
/// `fill:color(display-p3 0.02 0.59 0.41)`). A browser skips a declaration
/// it cannot use and keeps the earlier `fill:#059669`; usvg takes the last
/// one and paints it black.
fn strip_css_color_functions(svg: &str) -> String {
    let mut out = String::with_capacity(svg.len());
    let mut rest = svg;
    while let Some(at) = rest.find(":color(") {
        // The declaration starts after the previous `;`, `{` or quote.
        let head = &rest[..at];
        let start = head
            .rfind([';', '{', '"', '\''])
            .map(|i| i + 1)
            .unwrap_or(0);
        let Some(close) = rest[at..].find(')') else {
            break;
        };
        let mut end = at + close + 1;
        if rest[end..].starts_with(';') {
            end += 1;
        }
        out.push_str(&rest[..start]);
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// Render `svg` centered into a transparent `size`×`size` PNG.
fn rasterize_svg(svg: &[u8], size: u32) -> Option<Vec<u8>> {
    use resvg::{tiny_skia, usvg};
    // Server-supplied SVG: only inline (`data:`) images, never files or
    // other references.
    let mut resolvers = usvg::Resolvers::default();
    resolvers.image_href.resolve_string = Box::new(|_, _, _| None);
    let tree = usvg::Tree::from_data(svg, &usvg::Options::default(), &resolvers).ok()?;
    let (w, h) = (tree.size().width(), tree.size().height());
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let scale = size as f32 / w.max(h);
    let dx = (size as f32 - w * scale) / 2.0;
    let dy = (size as f32 - h * scale) / 2.0;
    let mut pixmap = tiny_skia::Pixmap::new(size, size)?;
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(scale, scale).post_translate(dx, dy),
        &mut pixmap.as_mut(),
    );
    pixmap.encode_png().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_icons_become_png() {
        let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 12"><rect width="24" height="12" fill="red"/></svg>"#;
        let url = format!(
            "data:image/svg+xml;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(svg)
        );
        let out = platform_data_url(&url).unwrap();
        let png = base64::engine::general_purpose::STANDARD
            .decode(out.strip_prefix("data:image/png;base64,").unwrap())
            .unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn css_color_functions_are_dropped_keeping_the_fallback() {
        let svg = r##"<rect fill="#059669" style="fill:#059669;fill:color(display-p3 0.0196 0.5882 0.4118);fill-opacity:1;"/>"##;
        assert_eq!(
            strip_css_color_functions(svg),
            r##"<rect fill="#059669" style="fill:#059669;fill-opacity:1;"/>"##
        );
        let last = r#"<path style="stroke:red;stroke:color(srgb 1 0 0)"/>"#;
        assert_eq!(
            strip_css_color_functions(last),
            r#"<path style="stroke:red;"/>"#
        );
    }

    #[test]
    fn green_rect_with_p3_override_renders_green() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 4 4"><rect width="4" height="4" fill="#059669" style="fill:#059669;fill:color(display-p3 0.0196 0.5882 0.4118);"/></svg>"##;
        let url = format!(
            "data:image/svg+xml;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(svg)
        );
        let out = platform_data_url(&url).unwrap();
        let png = base64::engine::general_purpose::STANDARD
            .decode(out.strip_prefix("data:image/png;base64,").unwrap())
            .unwrap();
        let pixmap = resvg::tiny_skia::Pixmap::decode_png(&png).unwrap();
        let center = pixmap.pixel(RASTER_SIZE / 2, RASTER_SIZE / 2).unwrap();
        assert_eq!(
            (center.red(), center.green(), center.blue()),
            (0x05, 0x96, 0x69)
        );
    }

    #[test]
    fn raster_icons_pass_through_and_broken_svg_is_dropped() {
        let png = "data:image/png;base64,iVBORw0KGgo=";
        assert_eq!(platform_data_url(png).as_deref(), Some(png));
        let broken = format!(
            "data:image/svg+xml;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(b"<svg")
        );
        assert_eq!(platform_data_url(&broken), None);
    }
}
