use kurbo::{BezPath, Line, ParamCurve};
use rustc_hash::FxHashMap;
use ttf_parser::{GlyphId, OutlineBuilder};
use typst_library::foundations::Smart;
use typst_library::layout::{Abs, Em, Frame, FrameItem, HideElem, Point, Size};
use typst_library::text::{
    BottomEdge, BottomEdgeMetric, DecoLine, Decoration, EmphasisMarkStyle, FontInstance,
    Glyph, TextEdgeBounds, TextElem, TextItem, TopEdge, TopEdgeMetric,
    resolve_active_emphasis_marks,
};
use typst_library::visualize::{
    Curve, FillRule, FixedStroke, Geometry, LineJoin, Paint, Shape,
};
use typst_syntax::Span;
use typst_utils::{Numeric, SliceExt};
use unicode_script::{Script, UnicodeScript};
use unicode_segmentation::UnicodeSegmentation;

use super::Line as InlineLine;
use super::collect::Item;
use crate::shapes::styled_rect;

/// Minimum downward underline offset (relative to the baseline) when an
/// auto-positioned underline span contains CJK glyphs, providing consistent
/// clearance below Han/Kana/Hangul bottom strokes across fonts whose
/// `post.underlinePosition` is too shallow.
const CJK_UNDERLINE_OFFSET_MIN: Em = Em::new(0.25);

/// Minimum clearance between the deepest CJK glyph bottom bound in a span and
/// the top edge of the underline stroke when `offset` is `auto`.
const CJK_UNDERLINE_CLEARANCE_GAP: Em = Em::new(0.05);

/// Minimum auto underline thickness when a span contains CJK glyphs, guarding
/// against pathologically thin `post.underlineThickness` metrics (such as
/// `0.02em` in macOS Songti/STSong/Kaiti/STHeiti).
const CJK_UNDERLINE_THICKNESS_MIN: Em = Em::new(0.05);

/// Default downward offset from the glyph baseline to the top edge of a
/// bottom emphasis mark (aligned with GB/T 15834 emphasis dots).
const EMPHASIS_MARK_BOTTOM_TOP_OFFSET: Em = Em::new(0.34);

/// Default upward distance from the glyph baseline to the bottom edge of a top
/// emphasis mark (clearing typical CJK top bounds and Latin ascenders while
/// staying below previous-line descenders at default paragraph leading).
const EMPHASIS_MARK_TOP_BOTTOM_OFFSET: Em = Em::new(0.86);

/// Minimum clearance above the tallest actual glyph ink top bound in a run
/// when auto-positioning a top emphasis mark (prevents collisions with tall
/// stacked diacritics such as Vietnamese `Ẳ`).
const EMPHASIS_MARK_TOP_GLYPH_GAP: Em = Em::new(0.06);

/// Minimum clearance between an active underline's bottom edge and a bottom
/// emphasis mark's top edge (W3C CLREQ line-first, dot-below stacking), or
/// symmetrically between an overline's top edge and a top emphasis mark.
const EMPHASIS_MARK_LINE_CLEARANCE: Em = Em::new(0.11);

const EMPHASIS_DOT_RADIUS: Em = Em::new(0.068);
const EMPHASIS_OPEN_DOT_STROKE: Em = Em::new(0.028);
const EMPHASIS_CIRCLE_RADIUS: Em = Em::new(0.115);
const EMPHASIS_OPEN_CIRCLE_RADIUS: Em = Em::new(0.105);
const EMPHASIS_OPEN_CIRCLE_STROKE: Em = Em::new(0.032);
const EMPHASIS_SESAME_WIDTH: Em = Em::new(0.16);
const EMPHASIS_SESAME_HEIGHT: Em = Em::new(0.24);
const EMPHASIS_OPEN_SESAME_STROKE: Em = Em::new(0.026);

/// Lookup key identifying one underline decoration on a glyph group within a line.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct UnderlineEntryKey {
    /// Index of the inline [`Item`] in the line's visual order.
    pub item_idx: usize,
    /// Index of the `(font, y_offset, size)` glyph group inside
    /// [`ShapedText::build`](super::ShapedText::build).
    pub group_idx: usize,
    /// Index of the [`Decoration`] inside `TextElem::deco`.
    pub deco_idx: usize,
}

/// Unified cross-run underline parameters resolved for a single glyph group
/// inside a [`ShapedText`](super::ShapedText) run.
#[derive(Debug, Copy, Clone)]
pub struct ResolvedUnderline {
    /// Unified downward distance from the unshifted span baseline (positive downwards).
    pub offset: Abs,
    /// Unified stroke thickness used when `stroke.thickness` is `auto`.
    pub thickness: Abs,
    /// Start-side horizontal extension (positive extends outward, negative trims inward).
    pub start_extent: Abs,
    /// End-side horizontal extension (positive extends outward, negative trims inward).
    pub end_extent: Abs,
    /// Vertical compensation for non-script GPOS glyph `y_offset` so cursive
    /// runs stay aligned with the span baseline.
    pub y_compensation: Abs,
    /// Whether this glyph group starts the visible underline span.
    pub is_span_start: bool,
    /// Whether this glyph group ends the visible underline span.
    pub is_span_end: bool,
}

/// Precomputed cross-run underline layout for a single visual line.
#[derive(Debug, Default)]
pub struct LineUnderlinePlan {
    entries: FxHashMap<UnderlineEntryKey, ResolvedUnderline>,
}

impl LineUnderlinePlan {
    /// Look up the resolved underline parameters for `key`.
    pub fn get(&self, key: UnderlineEntryKey) -> Option<ResolvedUnderline> {
        self.entries.get(&key).copied()
    }
}

/// Key grouping contiguous glyph runs that share the same underline decoration
/// layer and script baseline shift on a visual line.
#[derive(Clone, Eq, PartialEq)]
struct UnderlineSpanKey {
    deco: Decoration,
    occurrence: usize,
    script_y_offset: Abs,
}

/// Per-group underline metrics collected during visual-line planning.
struct UnderlineRunMetric<'a> {
    font: &'a FontInstance,
    glyph_size: Abs,
    weight: u16,
    width: Abs,
    y_compensation: Abs,
    has_cjk: bool,
    max_cjk_bottom: Option<Abs>,
}

/// Accumulated members and metrics for one contiguous underline span on a line.
struct UnderlineSpanAcc<'a> {
    extent: Abs,
    explicit_offset: Option<Abs>,
    explicit_thickness: Option<Abs>,
    members: Vec<UnderlineEntryKey>,
    runs: Vec<UnderlineRunMetric<'a>>,
}

/// Plan unified underline metrics across contiguous runs on a visual line.
///
/// Returns `None` when the line contains no underline decorations so normal
/// lines incur zero allocations.
pub fn plan_line_underlines(
    line: &InlineLine<'_>,
    justification_ratio: f64,
    extra_justification: Abs,
) -> Option<LineUnderlinePlan> {
    let has_underline = line.items.iter().any(|item| {
        item.text().is_some_and(|shaped| {
            shaped
                .styles
                .get_cloned(TextElem::deco)
                .iter()
                .any(|deco| matches!(deco.line, DecoLine::Underline { .. }))
        })
    });
    if !has_underline {
        return None;
    }

    let mut spans: Vec<UnderlineSpanAcc<'_>> = Vec::new();
    let mut active: Vec<(UnderlineSpanKey, usize)> = Vec::new();

    for (item_idx, (_, item)) in line.items.indexed_iter().enumerate() {
        match &**item {
            Item::Tag(_) | Item::Skip(_) => {}
            Item::Absolute(v, _) if v.is_zero() => {}
            Item::Absolute(..) | Item::Fractional(..) | Item::Frame(..) => {
                active.clear();
            }
            Item::Text(shaped) => {
                if shaped.glyphs.is_empty() {
                    continue;
                }
                if shaped.styles.get(HideElem::hidden) {
                    active.clear();
                    continue;
                }

                let text_size = shaped.styles.resolve(TextElem::size);
                let shift = shaped.styles.resolve(TextElem::baseline);
                let has_script_shift =
                    shaped.styles.get(TextElem::shift_settings).is_some();
                let decos = shaped.styles.get_cloned(TextElem::deco);
                let weight = shaped.variant.weight.to_number();
                let kept_range = shaped.glyphs.kept_range();

                let mut glyph_idx = 0usize;
                for (group_idx, ((_, y_offset, glyph_size), group)) in shaped
                    .glyphs
                    .all()
                    .group_by_key(|g| (g.font.clone(), g.y_offset, g.size))
                    .enumerate()
                {
                    let group_start = glyph_idx;
                    glyph_idx += group.len();

                    let y_offset_abs = y_offset.at(text_size);
                    let script_y_offset =
                        if has_script_shift { y_offset_abs } else { Abs::zero() };
                    let y_compensation = y_offset_abs - script_y_offset;

                    let mut has_kept = false;
                    let mut group_kept_width = Abs::zero();
                    let mut group_has_cjk = false;
                    let mut group_max_cjk_bottom: Option<Abs> = None;

                    for (offset_in_group, g) in group.iter().enumerate() {
                        if !kept_range.contains(&(group_start + offset_in_group)) {
                            continue;
                        }
                        has_kept = true;
                        let (just_left, just_right) = g.justified_adjustments(
                            justification_ratio,
                            extra_justification,
                            glyph_size,
                        );
                        group_kept_width +=
                            (g.x_advance + just_left + just_right).at(glyph_size);
                        if shaped_glyph_is_cjk(shaped.text, shaped.base, g) {
                            group_has_cjk = true;
                            if let Some(bbox) =
                                g.font.ttf().glyph_bounding_box(GlyphId(g.glyph_id))
                            {
                                let bottom = shift
                                    - y_compensation
                                    - g.font.to_em(bbox.y_min).at(g.size);
                                group_max_cjk_bottom = Some(
                                    group_max_cjk_bottom
                                        .map_or(bottom, |prev| prev.max(bottom)),
                                );
                            }
                        }
                    }

                    // Skip trimmed or zero-advance glyph groups (such as combining
                    // diacritics with HarfBuzz GPOS `y_offset`) without breaking
                    // active underline spans.
                    if !has_kept || group_kept_width <= Abs::zero() {
                        continue;
                    }

                    let mut group_keys: Vec<(
                        usize,
                        UnderlineSpanKey,
                        Option<Abs>,
                        Option<Abs>,
                    )> = Vec::new();
                    for (deco_idx, deco) in decos.iter().enumerate() {
                        let DecoLine::Underline { stroke, offset, .. } = &deco.line
                        else {
                            continue;
                        };
                        let occurrence =
                            decos[..deco_idx].iter().filter(|prev| *prev == deco).count();
                        group_keys.push((
                            deco_idx,
                            UnderlineSpanKey {
                                deco: deco.clone(),
                                occurrence,
                                script_y_offset,
                            },
                            offset.custom(),
                            stroke.thickness.custom(),
                        ));
                    }

                    active.retain(|(active_key, _)| {
                        group_keys.iter().any(|(_, k, _, _)| k == active_key)
                    });

                    let font = &group[0].font;
                    for (deco_idx, key, explicit_offset, explicit_thickness) in group_keys
                    {
                        let span_id = if let Some(&(_, id)) =
                            active.iter().find(|(active_key, _)| *active_key == key)
                        {
                            id
                        } else {
                            let id = spans.len();
                            spans.push(UnderlineSpanAcc {
                                extent: key.deco.extent,
                                explicit_offset,
                                explicit_thickness,
                                members: Vec::new(),
                                runs: Vec::new(),
                            });
                            active.push((key, id));
                            id
                        };

                        let acc = &mut spans[span_id];
                        acc.members.push(UnderlineEntryKey {
                            item_idx,
                            group_idx,
                            deco_idx,
                        });
                        acc.runs.push(UnderlineRunMetric {
                            font,
                            glyph_size,
                            weight,
                            width: group_kept_width,
                            y_compensation,
                            has_cjk: group_has_cjk,
                            max_cjk_bottom: group_max_cjk_bottom,
                        });
                    }
                }
            }
        }
    }

    let mut entries = FxHashMap::default();
    for span in spans {
        if span.runs.is_empty() {
            continue;
        }
        emit_resolved_span(&mut entries, &span);
    }

    Some(LineUnderlinePlan { entries })
}

fn emit_resolved_span(
    entries: &mut FxHashMap<UnderlineEntryKey, ResolvedUnderline>,
    span: &UnderlineSpanAcc<'_>,
) {
    let n = span.members.len();
    // Allocate positive/negative extent once across the full outer span so
    // pure-Western size partitions never double-trim or overlap at interior
    // font-size boundaries.
    let mut start_extents = vec![Abs::zero(); n];
    let mut end_extents = vec![Abs::zero(); n];
    if span.extent >= Abs::zero() {
        start_extents[0] = span.extent;
        end_extents[n - 1] = span.extent;
    } else {
        let mut rem_left = -span.extent;
        for k in 0..n {
            let take = rem_left.min(span.runs[k].width);
            start_extents[k] = -take;
            rem_left -= take;
            if rem_left <= Abs::zero() {
                break;
            }
        }
        let mut rem_right = -span.extent;
        for k in (0..n).rev() {
            let take = rem_right.min(span.runs[k].width);
            end_extents[k] = -take;
            rem_right -= take;
            if rem_right <= Abs::zero() {
                break;
            }
        }
    }

    let is_visible =
        |k: usize| span.runs[k].width + start_extents[k] + end_extents[k] > Abs::zero();
    let global_first_visible = (0..n).find(|&k| is_visible(k));
    let global_last_visible = (0..n).rev().find(|&k| is_visible(k));

    let span_has_cjk = span.runs.iter().any(|r| r.has_cjk);
    let mut partition_ranges: Vec<(usize, usize)> = Vec::new();
    if span_has_cjk {
        partition_ranges.push((0, n));
    } else {
        // Keep pure-Western mixed-size runs (e.g. 12pt descenders next to
        // 48pt text) partitioned by font size so upstream descender evasion is
        // preserved while same-size font/weight runs still unify.
        let mut start = 0;
        while start < n {
            let size = span.runs[start].glyph_size;
            let mut end = start + 1;
            while end < n && span.runs[end].glyph_size == size {
                end += 1;
            }
            partition_ranges.push((start, end));
            start = end;
        }
    }

    /// Resolved metrics and visibility bounds for one metric partition of a span.
    struct ResolvedPartition {
        start: usize,
        end: usize,
        offset: Abs,
        thickness: Abs,
        effective_offset: Abs,
        first_visible: Option<usize>,
        last_visible: Option<usize>,
    }

    let resolved_parts: Vec<ResolvedPartition> = partition_ranges
        .into_iter()
        .filter_map(|(start, end)| {
            let (offset, thickness) = resolve_span_underline_metrics(
                &span.runs[start..end],
                span.explicit_thickness,
            )?;
            let effective_offset = span.explicit_offset.unwrap_or(offset);
            let first_visible = (start..end).find(|&k| is_visible(k));
            let last_visible = (start..end).rev().find(|&k| is_visible(k));
            Some(ResolvedPartition {
                start,
                end,
                offset,
                thickness,
                effective_offset,
                first_visible,
                last_visible,
            })
        })
        .collect();

    for (p_idx, part) in resolved_parts.iter().enumerate() {
        let prev_visible_offset = resolved_parts[..p_idx]
            .iter()
            .rev()
            .find(|prev| prev.first_visible.is_some())
            .map(|prev| prev.effective_offset);
        let next_visible_offset = resolved_parts[p_idx + 1..]
            .iter()
            .find(|next| next.first_visible.is_some())
            .map(|next| next.effective_offset);
        let same_prev_plane = prev_visible_offset == Some(part.effective_offset);
        let same_next_plane = next_visible_offset == Some(part.effective_offset);

        for k in part.start..part.end {
            entries.insert(
                span.members[k],
                ResolvedUnderline {
                    offset: part.offset,
                    thickness: part.thickness,
                    start_extent: start_extents[k],
                    end_extent: end_extents[k],
                    y_compensation: span.runs[k].y_compensation,
                    is_span_start: global_first_visible == Some(k)
                        || (!same_prev_plane && part.first_visible == Some(k)),
                    is_span_end: global_last_visible == Some(k)
                        || (!same_next_plane && part.last_visible == Some(k)),
                },
            );
        }
    }
}

fn resolve_span_underline_metrics(
    runs: &[UnderlineRunMetric<'_>],
    explicit_thickness: Option<Abs>,
) -> Option<(Abs, Abs)> {
    let first = runs.first()?;
    let span_size = runs.iter().map(|r| r.glyph_size).fold(Abs::zero(), Abs::max);
    let span_has_cjk = runs.iter().any(|r| r.has_cjk);

    let max_size_runs: Vec<&UnderlineRunMetric<'_>> =
        runs.iter().filter(|r| r.glyph_size == span_size).collect();
    let candidates: Vec<&UnderlineRunMetric<'_>> = if span_has_cjk {
        max_size_runs
    } else {
        let positive_runs: Vec<&UnderlineRunMetric<'_>> = max_size_runs
            .iter()
            .copied()
            .filter(|r| r.font.metrics().underline.thickness > Em::zero())
            .collect();
        if positive_runs.is_empty() { max_size_runs } else { positive_runs }
    };

    let min_weight = candidates.iter().map(|r| r.weight).min().unwrap_or(first.weight);
    let base_runs: Vec<&UnderlineRunMetric<'_>> =
        candidates.into_iter().filter(|r| r.weight == min_weight).collect();

    let thickness = if span_has_cjk {
        let cjk_base: Vec<&UnderlineRunMetric<'_>> =
            base_runs.iter().copied().filter(|r| r.has_cjk).collect();
        let chosen = if cjk_base.is_empty() { &base_runs } else { &cjk_base };
        chosen
            .iter()
            .map(|r| {
                r.font
                    .metrics()
                    .underline
                    .thickness
                    .max(CJK_UNDERLINE_THICKNESS_MIN)
                    .at(r.glyph_size)
            })
            .fold(Abs::zero(), Abs::max)
    } else {
        base_runs
            .iter()
            .map(|r| r.font.metrics().underline.thickness.at(r.glyph_size))
            .fold(Abs::zero(), Abs::max)
    };

    let mut offset = -first.font.metrics().underline.position.at(first.glyph_size);
    for r in &runs[1..] {
        offset.set_max(-r.font.metrics().underline.position.at(r.glyph_size));
    }

    if span_has_cjk {
        let effective_thickness = explicit_thickness.unwrap_or(thickness);
        offset.set_max(CJK_UNDERLINE_OFFSET_MIN.at(span_size));
        if let Some(max_cjk_bottom) =
            runs.iter().filter_map(|r| r.max_cjk_bottom).reduce(Abs::max)
        {
            offset.set_max(
                max_cjk_bottom
                    + effective_thickness / 2.0
                    + CJK_UNDERLINE_CLEARANCE_GAP.at(span_size),
            );
        }
    }

    Some((offset, thickness))
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c.script(),
        Script::Han
            | Script::Hiragana
            | Script::Katakana
            | Script::Hangul
            | Script::Bopomofo
    ) || matches!(c, '\u{3005}' | '\u{30FC}')
}

fn is_cjk_punctuation_char(c: char) -> bool {
    matches!(
        c,
        '\u{3000}'..='\u{303F}'
            | '\u{FE30}'..='\u{FE6F}'
            | '\u{FF01}'..='\u{FF65}'
            | '\u{FFE0}'..='\u{FFE6}'
    )
}

fn is_cjk_underline_char(c: char) -> bool {
    is_cjk_char(c) || is_cjk_punctuation_char(c)
}

fn shaped_glyph_is_cjk(full_text: &str, base: usize, glyph: &super::ShapedGlyph) -> bool {
    if let (Some(start), Some(end)) =
        (glyph.range.start.checked_sub(base), glyph.range.end.checked_sub(base))
        && let Some(slice) = full_text.get(start..end)
    {
        return slice.chars().any(is_cjk_underline_char);
    }
    is_cjk_underline_char(glyph.c)
}

fn glyph_skips_underline_evade(text: &TextItem, glyph: &Glyph) -> bool {
    text.text
        .get(glyph.range())
        .is_some_and(|slice| slice.chars().any(is_cjk_underline_char))
}

/// The vertical outer edge of an underline or overline that was actually drawn
/// onto a line frame (used to coordinate emphasis-mark placement with the exact
/// rendered geometry).
#[derive(Debug, Copy, Clone)]
pub enum DrawnDecoEdge {
    /// Bottom edge (`y + thickness / 2`) of a drawn underline segment.
    UnderlineBottom(Abs),
    /// Top edge (`y - thickness / 2`) of a drawn overline segment.
    OverlineTop(Abs),
}

/// Add line decorations to a single run of shaped text.
///
/// Returns the outer vertical edge of a drawn underline or overline when at
/// least one segment is actually emitted to `frame`.
pub fn decorate(
    frame: &mut Frame,
    deco: &Decoration,
    text: &TextItem,
    width: Abs,
    shift: Abs,
    pos: Point,
    resolved_underline: Option<ResolvedUnderline>,
) -> Option<DrawnDecoEdge> {
    let font_metrics = text.font.metrics();

    if let DecoLine::Highlight { fill, stroke, top_edge, bottom_edge, radius } =
        &deco.line
    {
        let (top, bottom) = determine_edges(text, *top_edge, *bottom_edge);
        let size = Size::new(width + 2.0 * deco.extent, top + bottom);
        let sides = styled_rect(size, radius, fill.clone(), stroke);
        let origin = Point::new(pos.x - deco.extent, pos.y - top - shift);
        frame.prepend_multiple(
            sides
                .into_iter()
                .map(|shape| (origin, FrameItem::Shape(shape, Span::detached()))),
        );
        return None;
    }

    let (
        stroke,
        default_offset,
        default_thickness,
        offset,
        evade,
        background,
        is_underline,
        is_overline,
        start_extent,
        end_extent,
        y_compensation,
        is_span_start,
        is_span_end,
    ) = match &deco.line {
        DecoLine::Strikethrough { stroke, offset, background } => (
            stroke,
            -font_metrics.strikethrough.position.at(text.size),
            font_metrics.strikethrough.thickness.at(text.size),
            offset,
            false,
            *background,
            false,
            false,
            deco.extent,
            deco.extent,
            Abs::zero(),
            true,
            true,
        ),
        DecoLine::Overline { stroke, offset, evade, background } => (
            stroke,
            -font_metrics.overline.position.at(text.size),
            font_metrics.overline.thickness.at(text.size),
            offset,
            *evade,
            *background,
            false,
            true,
            deco.extent,
            deco.extent,
            Abs::zero(),
            true,
            true,
        ),
        DecoLine::Underline { stroke, offset, evade, background } => {
            let (
                def_offset,
                def_thickness,
                start_ext,
                end_ext,
                y_comp,
                span_start,
                span_end,
            ) = match resolved_underline {
                Some(resolved) => (
                    resolved.offset,
                    resolved.thickness,
                    resolved.start_extent,
                    resolved.end_extent,
                    resolved.y_compensation,
                    resolved.is_span_start,
                    resolved.is_span_end,
                ),
                None => (
                    -font_metrics.underline.position.at(text.size),
                    font_metrics.underline.thickness.at(text.size),
                    deco.extent,
                    deco.extent,
                    Abs::zero(),
                    true,
                    true,
                ),
            };
            (
                stroke,
                def_offset,
                def_thickness,
                offset,
                *evade,
                *background,
                true,
                false,
                start_ext,
                end_ext,
                y_comp,
                span_start,
                span_end,
            )
        }
        _ => return None,
    };

    let offset = offset.unwrap_or(default_offset) - shift + y_compensation;
    let stroke = stroke
        .clone()
        .unwrap_or(FixedStroke::from_pair(text.fill.as_decoration(), default_thickness));

    let gap_padding = 0.08 * text.size;
    let min_width = 0.162 * text.size;

    let start = pos.x - start_extent;
    let end = pos.x + width + end_extent;

    if end <= start {
        return None;
    }

    let mut drew_any = false;
    let mut push_segment = |from: Abs, to: Abs, prepend: bool, allow_short: bool| {
        let target_x = to - from;
        if target_x <= Abs::zero() {
            return;
        }
        if target_x >= min_width || !evade || allow_short {
            let origin = Point::new(from, pos.y + offset);
            let target = Point::new(target_x, Abs::zero());
            let shape = Geometry::Line(target).stroked(stroke.clone());

            if prepend {
                frame.prepend(origin, FrameItem::Shape(shape, Span::detached()));
            } else {
                frame.push(origin, FrameItem::Shape(shape, Span::detached()));
            }
            drew_any = true;
        }
    };

    let drawn_edge = |emitted: bool| -> Option<DrawnDecoEdge> {
        if !emitted {
            return None;
        }
        if is_underline {
            Some(DrawnDecoEdge::UnderlineBottom(pos.y + offset + stroke.thickness / 2.0))
        } else if is_overline {
            Some(DrawnDecoEdge::OverlineTop(pos.y + offset - stroke.thickness / 2.0))
        } else {
            None
        }
    };

    if !evade {
        push_segment(start, end, background, true);
        return drawn_edge(drew_any);
    }

    let line = Line::new(
        kurbo::Point::new(pos.x.to_raw(), offset.to_raw()),
        kurbo::Point::new((pos.x + width).to_raw(), offset.to_raw()),
    );

    let mut x = pos.x;
    let mut intersections = vec![];

    for glyph in text.glyphs.iter() {
        let advance = glyph.x_advance.at(text.size);
        if is_underline && glyph_skips_underline_evade(text, glyph) {
            x += advance;
            continue;
        }

        let dx = glyph.x_offset.at(text.size) + x;
        let mut builder =
            BezPathBuilder::new(font_metrics.units_per_em, text.size, dx.to_raw());

        let bbox = text.font.ttf().outline_glyph(GlyphId(glyph.id), &mut builder);
        let path = builder.finish();

        x += advance;

        // Only do the costly segments intersection test if the line
        // intersects the bounding box.
        let intersect = bbox.is_some_and(|bbox| {
            let y_min = -text.font.to_em(bbox.y_max).at(text.size);
            let y_max = -text.font.to_em(bbox.y_min).at(text.size);
            offset >= y_min && offset <= y_max
        });

        if intersect {
            // Find all intersections of segments with the line.
            intersections.extend(
                path.segments()
                    .flat_map(|seg| seg.intersect_line(line))
                    .map(|is| Abs::raw(line.eval(is.line_t).x)),
            );
        }
    }

    if intersections.is_empty() {
        let allow_short = is_underline && (!is_span_start || !is_span_end);
        push_segment(start, end, background, allow_short);
        return drawn_edge(drew_any);
    }

    // Add start and end points, taking padding into account.
    intersections.push(start - gap_padding);
    intersections.push(end + gap_padding);
    // When emitting the decorative line segments, we move from left to
    // right. The intersections are not necessarily in this order, yet.
    intersections.sort();

    for edge in intersections.windows(2) {
        let l = edge[0];
        let r = edge[1];

        // If we are too close, don't draw the segment.
        if r - l < gap_padding {
            continue;
        }

        let from = (l + gap_padding).max(start);
        let to = (r - gap_padding).min(end);
        let allow_short = is_underline
            && ((!is_span_start && from == start) || (!is_span_end && to == end));
        push_segment(from, to, background, allow_short);
    }

    drawn_edge(drew_any)
}

// Return the top/bottom edge of the text given the metric of the font.
fn determine_edges(
    text: &TextItem,
    top_edge: TopEdge,
    bottom_edge: BottomEdge,
) -> (Abs, Abs) {
    let mut top = Abs::zero();
    let mut bottom = Abs::zero();

    for g in text.glyphs.iter() {
        let (t, b) = text.font.edges(
            top_edge,
            bottom_edge,
            text.size,
            TextEdgeBounds::Glyph(g.id),
        );
        top.set_max(t);
        bottom.set_max(b);
    }

    (top, bottom)
}

struct EmphasisMarkShapeSpec {
    shape: Shape,
    size: Size,
    outer_half_h: Abs,
}

fn count_alphanumeric_graphemes(slice: &str) -> usize {
    slice
        .graphemes(true)
        .filter(|g| g.chars().next().is_some_and(char::is_alphanumeric))
        .count()
}

fn build_sesame_curve(width: Abs, height: Abs) -> Curve {
    let p = |fx: f64, fy: f64| Point::new(width * fx, height * fy);
    let mut curve = Curve::new();
    curve.move_(p(0.15, 0.06));
    curve.cubic(p(0.72, 0.04), p(1.00, 0.56), p(0.84, 0.88));
    curve.cubic(p(0.68, 1.04), p(0.24, 0.96), p(0.14, 0.68));
    curve.cubic(p(0.06, 0.44), p(0.02, 0.20), p(0.15, 0.06));
    curve.close();
    curve
}

fn build_emphasis_mark_shape(
    style: EmphasisMarkStyle,
    text_size: Abs,
    paint: Paint,
) -> EmphasisMarkShapeSpec {
    match style {
        EmphasisMarkStyle::Dot => {
            let radius = EMPHASIS_DOT_RADIUS.at(text_size);
            let size = Size::splat(radius * 2.0);
            EmphasisMarkShapeSpec {
                shape: Shape {
                    geometry: Geometry::Curve(Curve::ellipse(size)),
                    fill: Some(paint),
                    fill_rule: FillRule::NonZero,
                    stroke: None,
                },
                size,
                outer_half_h: radius,
            }
        }
        EmphasisMarkStyle::OpenDot => {
            let radius = EMPHASIS_DOT_RADIUS.at(text_size);
            let stroke_w = EMPHASIS_OPEN_DOT_STROKE.at(text_size);
            let size = Size::splat(radius * 2.0);
            EmphasisMarkShapeSpec {
                shape: Shape {
                    geometry: Geometry::Curve(Curve::ellipse(size)),
                    fill: None,
                    fill_rule: FillRule::NonZero,
                    stroke: Some(FixedStroke::from_pair(paint, stroke_w)),
                },
                size,
                outer_half_h: radius + stroke_w / 2.0,
            }
        }
        EmphasisMarkStyle::Circle => {
            let radius = EMPHASIS_CIRCLE_RADIUS.at(text_size);
            let size = Size::splat(radius * 2.0);
            EmphasisMarkShapeSpec {
                shape: Shape {
                    geometry: Geometry::Curve(Curve::ellipse(size)),
                    fill: Some(paint),
                    fill_rule: FillRule::NonZero,
                    stroke: None,
                },
                size,
                outer_half_h: radius,
            }
        }
        EmphasisMarkStyle::OpenCircle => {
            let radius = EMPHASIS_OPEN_CIRCLE_RADIUS.at(text_size);
            let stroke_w = EMPHASIS_OPEN_CIRCLE_STROKE.at(text_size);
            let size = Size::splat(radius * 2.0);
            EmphasisMarkShapeSpec {
                shape: Shape {
                    geometry: Geometry::Curve(Curve::ellipse(size)),
                    fill: None,
                    fill_rule: FillRule::NonZero,
                    stroke: Some(FixedStroke::from_pair(paint, stroke_w)),
                },
                size,
                outer_half_h: radius + stroke_w / 2.0,
            }
        }
        EmphasisMarkStyle::Sesame => {
            let width = EMPHASIS_SESAME_WIDTH.at(text_size);
            let height = EMPHASIS_SESAME_HEIGHT.at(text_size);
            let size = Size::new(width, height);
            EmphasisMarkShapeSpec {
                shape: Shape {
                    geometry: Geometry::Curve(build_sesame_curve(width, height)),
                    fill: Some(paint),
                    fill_rule: FillRule::NonZero,
                    stroke: None,
                },
                size,
                outer_half_h: height / 2.0,
            }
        }
        EmphasisMarkStyle::OpenSesame => {
            let width = EMPHASIS_SESAME_WIDTH.at(text_size);
            let height = EMPHASIS_SESAME_HEIGHT.at(text_size);
            let stroke_w = EMPHASIS_OPEN_SESAME_STROKE.at(text_size);
            let size = Size::new(width, height);
            let mut stroke = FixedStroke::from_pair(paint, stroke_w);
            stroke.join = LineJoin::Round;
            EmphasisMarkShapeSpec {
                shape: Shape {
                    geometry: Geometry::Curve(build_sesame_curve(width, height)),
                    fill: None,
                    fill_rule: FillRule::NonZero,
                    stroke: Some(stroke),
                },
                size,
                outer_half_h: height / 2.0 + stroke_w / 2.0,
            }
        }
    }
}

fn emit_emphasis_mark_run(
    frame: &mut Frame,
    text: &TextItem,
    pos: Point,
    mark_center_y: Abs,
    spec: &EmphasisMarkShapeSpec,
) {
    let origin_y = mark_center_y - spec.size.y / 2.0;
    let half_w = spec.size.x / 2.0;
    if !(origin_y.to_pt() as f32).is_finite()
        || !(spec.size.x.to_pt() as f32).is_finite()
        || !(spec.size.y.to_pt() as f32).is_finite()
        || origin_y.to_pt().abs() > 1e12
    {
        return;
    }

    let glyphs = &text.glyphs;
    let mut i = 0;
    let mut cursor_x = Abs::zero();

    while i < glyphs.len() {
        let range = glyphs[i].range();
        let cluster_start_x = cursor_x;
        let first_glyph_id = glyphs[i].id;
        let fallback_x_off = glyphs[i].x_offset.at(text.size);
        let mut base_x_off: Option<Abs> = None;
        let mut cluster_adv = Abs::zero();
        let mut cluster_glyphs = 0usize;

        while i < glyphs.len() && glyphs[i].range() == range {
            let adv = glyphs[i].x_advance.at(text.size);
            if base_x_off.is_none() && adv > Abs::zero() {
                base_x_off = Some(glyphs[i].x_offset.at(text.size));
            }
            cluster_adv += adv;
            cluster_glyphs += 1;
            i += 1;
        }
        cursor_x += cluster_adv;

        if cluster_adv <= Abs::zero() {
            continue;
        }
        let Some(slice) = text.text.get(range) else {
            continue;
        };
        let mark_count = count_alphanumeric_graphemes(slice);
        if mark_count == 0 {
            continue;
        }

        let x_off = base_x_off.unwrap_or(fallback_x_off);
        let visual_w = if cluster_glyphs == 1 {
            text.font
                .x_advance(first_glyph_id)
                .map_or(cluster_adv, |nat| nat.at(text.size).min(cluster_adv))
        } else {
            cluster_adv
        };

        if mark_count == 1 {
            let origin_x = pos.x + cluster_start_x + x_off + visual_w / 2.0 - half_w;
            if (origin_x.to_pt() as f32).is_finite() && origin_x.to_pt().abs() <= 1e12 {
                frame.push(
                    Point::new(origin_x, origin_y),
                    FrameItem::Shape(spec.shape.clone(), Span::detached()),
                );
            }
        } else {
            let count_f = mark_count as f64;
            for k in 0..mark_count {
                let frac = (k as f64 + 0.5) / count_f;
                let origin_x = pos.x + cluster_start_x + x_off + visual_w * frac - half_w;
                if (origin_x.to_pt() as f32).is_finite() && origin_x.to_pt().abs() <= 1e12
                {
                    frame.push(
                        Point::new(origin_x, origin_y),
                        FrameItem::Shape(spec.shape.clone(), Span::detached()),
                    );
                }
            }
        }
    }
}

/// Add per-cluster emphasis marks to a single run of shaped text, coordinating
/// bottom marks below any actually drawn underline (W3C CLREQ line-first,
/// dot-below) and top marks above any actually drawn overline.
pub fn decorate_emphasis_marks(
    frame: &mut Frame,
    decos: &[Decoration],
    text: &TextItem,
    y_compensation: Abs,
    pos: Point,
    drawn_underline_bottom: Option<Abs>,
    drawn_overline_top: Option<Abs>,
) {
    if text.glyphs.is_empty() {
        return;
    }
    let resolved = resolve_active_emphasis_marks(decos, text.lang);
    if resolved.top.is_none() && resolved.bottom.is_none() {
        return;
    }

    let glyph_baseline_y = pos.y + y_compensation;

    if let Some(mark) = resolved.bottom {
        let paint = mark.fill.clone().unwrap_or_else(|| text.fill.as_decoration());
        let spec = build_emphasis_mark_shape(mark.style, text.size, paint);
        let center_y = match mark.offset {
            Smart::Custom(explicit) => glyph_baseline_y + explicit,
            Smart::Auto => {
                let base_top =
                    glyph_baseline_y + EMPHASIS_MARK_BOTTOM_TOP_OFFSET.at(text.size);
                let mark_top = match drawn_underline_bottom {
                    Some(ul_bottom) => base_top
                        .max(ul_bottom + EMPHASIS_MARK_LINE_CLEARANCE.at(text.size)),
                    None => base_top,
                };
                mark_top + spec.outer_half_h
            }
        };
        emit_emphasis_mark_run(frame, text, pos, center_y, &spec);
    }

    if let Some(mark) = resolved.top {
        let paint = mark.fill.clone().unwrap_or_else(|| text.fill.as_decoration());
        let spec = build_emphasis_mark_shape(mark.style, text.size, paint);
        let center_y = match mark.offset {
            Smart::Custom(explicit) => glyph_baseline_y + explicit,
            Smart::Auto => {
                let mut max_glyph_top = Abs::zero();
                for glyph in &text.glyphs {
                    let (top_edge, _) = text.font.edges(
                        TopEdge::Metric(TopEdgeMetric::Bounds),
                        BottomEdge::Metric(BottomEdgeMetric::Bounds),
                        text.size,
                        TextEdgeBounds::Glyph(glyph.id),
                    );
                    max_glyph_top.set_max(top_edge);
                }
                let min_top_clearance = EMPHASIS_MARK_TOP_BOTTOM_OFFSET
                    .at(text.size)
                    .max(max_glyph_top + EMPHASIS_MARK_TOP_GLYPH_GAP.at(text.size));
                let base_bottom = glyph_baseline_y - min_top_clearance;
                let mark_bottom = match drawn_overline_top {
                    Some(ov_top) => base_bottom
                        .min(ov_top - EMPHASIS_MARK_LINE_CLEARANCE.at(text.size)),
                    None => base_bottom,
                };
                mark_bottom - spec.outer_half_h
            }
        };
        emit_emphasis_mark_run(frame, text, pos, center_y, &spec);
    }
}

/// Builds a kurbo [`BezPath`] for a glyph.
struct BezPathBuilder {
    path: BezPath,
    units_per_em: f64,
    font_size: Abs,
    x_offset: f64,
}

impl BezPathBuilder {
    fn new(units_per_em: f64, font_size: Abs, x_offset: f64) -> Self {
        Self {
            path: BezPath::new(),
            units_per_em,
            font_size,
            x_offset,
        }
    }

    fn finish(self) -> BezPath {
        self.path
    }

    fn p(&self, x: f32, y: f32) -> kurbo::Point {
        kurbo::Point::new(self.s(x) + self.x_offset, -self.s(y))
    }

    fn s(&self, v: f32) -> f64 {
        Em::from_units(v, self.units_per_em).at(self.font_size).to_raw()
    }
}

impl OutlineBuilder for BezPathBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        self.path.move_to(self.p(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.path.line_to(self.p(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.path.quad_to(self.p(x1, y1), self.p(x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.path.curve_to(self.p(x1, y1), self.p(x2, y2), self.p(x, y));
    }

    fn close(&mut self) {
        self.path.close_path();
    }
}

#[cfg(test)]
mod tests {
    use comemo::Track;
    use typst_library::diag::{FileError, FileResult};
    use typst_library::engine::{Engine, Route, Sink, Traced};
    use typst_library::foundations::{
        Bytes, Datetime, Duration, Module, NativeRuleMap, Smart, StyleChain, Styles,
    };
    use typst_library::introspection::{EmptyIntrospector, Locator, Tag, TagFlags};
    use typst_library::layout::{
        Abs, Dir, Em, Frame, FrameItem, HideElem, OuterVAlignment, Point,
    };
    use typst_library::routines::Routines;
    use typst_library::text::{
        Covers, DecoLine, Decoration, Font, FontBook, FontFamily, FontList, FontWeight,
        Lang, ScriptKind, ShiftSettings, TextElem, TextSize,
    };
    use typst_library::visualize::{Color, Geometry, Paint, Stroke};
    use typst_library::{Library, LibraryBuilder, World};
    use typst_syntax::{FileId, RootedPath, Source, VirtualPath, VirtualRoot};
    use typst_utils::{LazyHash, Protected};

    use super::*;
    use crate::inline::collect::{Item, SpanMapper};
    use crate::inline::line::{Line as InlineLine, LogicalIndex, commit};
    use crate::inline::prepare::Preparation;
    use crate::inline::shaping::{Adjustability, Glyphs, ShapedGlyph, ShapedText};
    use crate::inline::{Config, Linebreaks};

    static TEST_ROUTINES: Routines = Routines {
        rules: NativeRuleMap::default,
        eval_string: |_, _, _, _, _, _, _, _, _| unimplemented!(),
        eval_closure: |_, _, _, _, _, _, _, _, _, _| unimplemented!(),
        realize: |_, _, _, _, _, _| unimplemented!(),
        layout_frame: |_, _, _, _, _| unimplemented!(),
        html_module: || Module::new("html", Default::default()),
        html_mathml_body: |_, _| None,
        html_span_filled: |content, _| content,
    };

    /// Build a self-contained TrueType font whose mapped codepoints share a
    /// simple rectangular glyph outline reaching down to `glyph_y_min` (in
    /// 1000-UPEM font units) and exact `post` underline metrics.
    fn build_synthetic_ttf(
        family: &str,
        weight: u16,
        underline_position: i16,
        underline_thickness: i16,
        glyph_y_min: i16,
        chars: &[char],
    ) -> Bytes {
        let encode_utf16be = |s: &str| -> Vec<u8> {
            s.encode_utf16().flat_map(u16::to_be_bytes).collect()
        };

        let mut sorted_chars: Vec<u32> = chars.iter().map(|&c| c as u32).collect();
        sorted_chars.sort_unstable();
        sorted_chars.dedup();
        let num_glyphs = 2u16; // 0 = .notdef, 1 = test rect glyph

        // head (54 bytes), indexToLocFormat = 1 (long 32-bit loca)
        let mut head = [0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[36..38].copy_from_slice(&50i16.to_be_bytes());
        head[38..40].copy_from_slice(&glyph_y_min.to_be_bytes());
        head[40..42].copy_from_slice(&950i16.to_be_bytes());
        head[42..44].copy_from_slice(&800i16.to_be_bytes());
        head[46..48].copy_from_slice(&8u16.to_be_bytes());
        head[48..50].copy_from_slice(&2i16.to_be_bytes());
        head[50..52].copy_from_slice(&1i16.to_be_bytes());

        // hhea (36 bytes)
        let mut hhea = [0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&860i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-140i16).to_be_bytes());
        hhea[10..12].copy_from_slice(&1000u16.to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

        // maxp (32 bytes)
        let mut maxp = [0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
        maxp[6..8].copy_from_slice(&4u16.to_be_bytes()); // maxPoints
        maxp[8..10].copy_from_slice(&1u16.to_be_bytes()); // maxContours

        // OS/2 (78 bytes, version 1) for weight class and typographic metrics
        let mut os2 = [0u8; 78];
        os2[0..2].copy_from_slice(&1u16.to_be_bytes());
        os2[4..6].copy_from_slice(&weight.to_be_bytes());
        os2[6..8].copy_from_slice(&5u16.to_be_bytes()); // usWidthClass = normal
        os2[62..64].copy_from_slice(
            &(if weight >= 600 { 0x20u16 } else { 0x40u16 }).to_be_bytes(),
        );
        os2[68..70].copy_from_slice(&860i16.to_be_bytes());
        os2[70..72].copy_from_slice(&(-140i16).to_be_bytes());
        os2[74..76].copy_from_slice(&860u16.to_be_bytes());
        os2[76..78].copy_from_slice(&140u16.to_be_bytes());

        // post (32 bytes, version 3.0) with exact underlinePosition & underlineThickness
        let mut post = [0u8; 32];
        post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        post[8..10].copy_from_slice(&underline_position.to_be_bytes());
        post[10..12].copy_from_slice(&underline_thickness.to_be_bytes());

        // hmtx: 2 glyphs, advance=1000, lsb=50
        let mut hmtx = Vec::new();
        for _ in 0..num_glyphs {
            hmtx.extend_from_slice(&1000u16.to_be_bytes());
            hmtx.extend_from_slice(&50i16.to_be_bytes());
        }

        // glyf: glyph 0 empty, glyph 1 simple 4-point rectangle (50, glyph_y_min)-(950, 800)
        let mut glyph1 = Vec::new();
        glyph1.extend_from_slice(&1i16.to_be_bytes()); // numberOfContours
        glyph1.extend_from_slice(&50i16.to_be_bytes()); // xMin
        glyph1.extend_from_slice(&glyph_y_min.to_be_bytes()); // yMin
        glyph1.extend_from_slice(&950i16.to_be_bytes()); // xMax
        glyph1.extend_from_slice(&800i16.to_be_bytes()); // yMax
        glyph1.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0]
        glyph1.extend_from_slice(&0u16.to_be_bytes()); // instructionLength
        // 4 on-curve flags (0x01 = ON_CURVE_POINT, 16-bit deltas)
        glyph1.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
        // x deltas: 50 -> 950 (+900) -> 950 (0) -> 50 (-900)
        for dx in [50i16, 900, 0, -900] {
            glyph1.extend_from_slice(&dx.to_be_bytes());
        }
        // y deltas: y_min -> y_min (0) -> 800 (800 - y_min) -> 800 (0)
        for dy in [glyph_y_min, 0, 800 - glyph_y_min, 0] {
            glyph1.extend_from_slice(&dy.to_be_bytes());
        }
        while glyph1.len() % 4 != 0 {
            glyph1.push(0);
        }

        // loca (long 32-bit offsets for 2 glyphs + sentinel)
        let mut loca = Vec::new();
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&(glyph1.len() as u32).to_be_bytes());

        // cmap format 12 mapping every char in sorted_chars to glyph 1
        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes()); // version
        cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
        cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID = Windows
        cmap.extend_from_slice(&10u16.to_be_bytes()); // encodingID = Unicode full
        cmap.extend_from_slice(&12u32.to_be_bytes()); // offset
        let sub_len = 16u32 + (sorted_chars.len() as u32) * 12;
        cmap.extend_from_slice(&12u16.to_be_bytes()); // format 12
        cmap.extend_from_slice(&0u16.to_be_bytes()); // reserved
        cmap.extend_from_slice(&sub_len.to_be_bytes());
        cmap.extend_from_slice(&0u32.to_be_bytes()); // language
        cmap.extend_from_slice(&(sorted_chars.len() as u32).to_be_bytes());
        for cp in sorted_chars {
            cmap.extend_from_slice(&cp.to_be_bytes());
            cmap.extend_from_slice(&cp.to_be_bytes());
            cmap.extend_from_slice(&1u32.to_be_bytes());
        }

        // name table (IDs 1=Family, 2=Subfamily, 6=PostScript)
        let subfam = if weight >= 600 { "Bold" } else { "Regular" };
        let ps = format!("{}-{subfam}", family.replace(' ', ""));
        let fam_b = encode_utf16be(family);
        let sub_b = encode_utf16be(subfam);
        let ps_b = encode_utf16be(&ps);
        let str_off = 6u16 + 3 * 12;
        let mut name = Vec::new();
        name.extend_from_slice(&0u16.to_be_bytes());
        name.extend_from_slice(&3u16.to_be_bytes());
        name.extend_from_slice(&str_off.to_be_bytes());
        let mut cur = 0u16;
        for (nid, b) in [(1u16, &fam_b), (2u16, &sub_b), (6u16, &ps_b)] {
            name.extend_from_slice(&3u16.to_be_bytes());
            name.extend_from_slice(&1u16.to_be_bytes());
            name.extend_from_slice(&0x0409u16.to_be_bytes());
            name.extend_from_slice(&nid.to_be_bytes());
            name.extend_from_slice(&(b.len() as u16).to_be_bytes());
            name.extend_from_slice(&cur.to_be_bytes());
            cur += b.len() as u16;
        }
        name.extend_from_slice(&fam_b);
        name.extend_from_slice(&sub_b);
        name.extend_from_slice(&ps_b);

        // SFNT table tags MUST be sorted in ascending ASCII order.
        let tables: [(&[u8; 4], &[u8]); 10] = [
            (b"OS/2", &os2),
            (b"cmap", &cmap),
            (b"glyf", &glyph1),
            (b"head", &head),
            (b"hhea", &hhea),
            (b"hmtx", &hmtx),
            (b"loca", &loca),
            (b"maxp", &maxp),
            (b"name", &name),
            (b"post", &post),
        ];

        let mut out = Vec::new();
        out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        out.extend_from_slice(&(tables.len() as u16).to_be_bytes());
        out.extend_from_slice(&128u16.to_be_bytes());
        out.extend_from_slice(&3u16.to_be_bytes());
        out.extend_from_slice(&32u16.to_be_bytes());

        let mut off = 12usize + tables.len() * 16;
        for (tag, data) in tables {
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&(off as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            off += (data.len() + 3) & !3;
        }
        for (_, data) in tables {
            out.extend_from_slice(data);
            let pad = (4 - (data.len() % 4)) % 4;
            out.resize(out.len() + pad, 0);
        }
        Bytes::new(out)
    }

    /// Minimal self-contained `World` with synthetic CJK TTF fixtures and embedded Typst fonts.
    struct DecoTestWorld {
        library: LazyHash<Library>,
        book: LazyHash<FontBook>,
        fonts: Vec<Font>,
        main: FileId,
    }

    impl DecoTestWorld {
        fn new() -> Self {
            let mut fonts: Vec<Font> = typst_assets::fonts()
                .flat_map(|blob| Font::iter(Bytes::new(blob)))
                .collect();

            let cjk_chars =
                ['中', '文', '排', '版', '粗', '体', 'あ', '한', '，', '（', '）'];
            // Models macOS Songti SC / STSong: shallow post.underlinePosition (-0.133em)
            // intersecting Han bottom strokes (-0.180em) and thin 0.020em thickness.
            fonts.push(
                Font::new(
                    build_synthetic_ttf("MockSongti", 400, -133, 20, -180, &cjk_chars),
                    0,
                )
                .unwrap(),
            );
            fonts.push(
                Font::new(
                    build_synthetic_ttf("MockSongti", 700, -133, 20, -180, &cjk_chars),
                    0,
                )
                .unwrap(),
            );
            // Models a deep CJK font (bottom stroke at -0.240em) with healthy 0.058em stroke.
            fonts.push(
                Font::new(
                    build_synthetic_ttf("MockDeepCJK", 400, -150, 58, -240, &cjk_chars),
                    0,
                )
                .unwrap(),
            );

            let book = FontBook::from_fonts(&fonts);
            let library = LibraryBuilder::from_routines(&TEST_ROUTINES).build();
            Self {
                library: LazyHash::new(library),
                book: LazyHash::new(book),
                fonts,
                main: FileId::new(RootedPath::new(
                    VirtualRoot::Project,
                    VirtualPath::new("main.typ").unwrap(),
                )),
            }
        }
    }

    impl World for DecoTestWorld {
        fn library(&self) -> &LazyHash<Library> {
            &self.library
        }
        fn book(&self) -> &LazyHash<FontBook> {
            &self.book
        }
        fn main(&self) -> FileId {
            self.main
        }
        fn source(&self, id: FileId) -> FileResult<Source> {
            Err(FileError::NotFound(id.vpath().get_without_slash().into()))
        }
        fn file(&self, id: FileId) -> FileResult<Bytes> {
            Err(FileError::NotFound(id.vpath().get_without_slash().into()))
        }
        fn font(&self, index: usize) -> Option<Font> {
            self.fonts.get(index).cloned()
        }
        fn today(&self, _offset: Option<Duration>) -> Option<Datetime> {
            None
        }
    }

    /// Horizontal decoration line segment extracted from a laid-out `Frame`.
    #[derive(Debug, Clone)]
    struct LineSegment {
        x0: f64,
        x1: f64,
        y: f64,
        thickness: f64,
        paint: Paint,
    }

    fn collect_line_segments(frame: &Frame, origin: Point, out: &mut Vec<LineSegment>) {
        for (pos, item) in frame.items() {
            let next = Point::new(origin.x + pos.x, origin.y + pos.y);
            match item {
                FrameItem::Group(group) => collect_line_segments(&group.frame, next, out),
                FrameItem::Shape(shape, _) => {
                    if let Geometry::Line(target) = shape.geometry
                        && target.y.to_pt().abs() < 1e-3
                        && target.x.to_pt() > 0.0
                        && let Some(stroke) = &shape.stroke
                    {
                        out.push(LineSegment {
                            x0: next.x.to_pt(),
                            x1: (next.x + target.x).to_pt(),
                            y: next.y.to_pt(),
                            thickness: stroke.thickness.to_pt(),
                            paint: stroke.paint.clone(),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    fn default_underline_deco() -> Decoration {
        Decoration {
            line: DecoLine::Underline {
                stroke: Stroke::default(),
                offset: Smart::Auto,
                evade: true,
                background: false,
            },
            extent: Abs::zero(),
        }
    }

    fn make_styles(
        families: Vec<FontFamily>,
        size_pt: f64,
        weight: u16,
        fill: Option<Color>,
        decos: Vec<Decoration>,
        hidden: bool,
    ) -> Styles {
        let mut styles = Styles::new();
        styles.set(TextElem::font, FontList::new(families).unwrap());
        styles.set(TextElem::size, TextSize(Abs::pt(size_pt).into()));
        styles.set(TextElem::weight, FontWeight::from_number(weight));
        if let Some(c) = fill {
            styles.set(TextElem::fill, Paint::Solid(c));
        }
        if !decos.is_empty() {
            styles.set(TextElem::deco, decos.into());
        }
        if hidden {
            styles.set(HideElem::hidden, true);
        }
        styles
    }

    fn shape_run<'a>(
        world: &DecoTestWorld,
        base: usize,
        text: &'a str,
        styles: StyleChain<'a>,
        y_offset: Em,
    ) -> ShapedText<'a> {
        let size = styles.resolve(TextElem::size);
        let variant = typst_library::text::variant(styles);
        let variations = styles.get_cloned(TextElem::variations);
        let book = world.book();
        let mut glyphs = Vec::new();
        for (rel, c) in text.char_indices() {
            let ch_end = rel + c.len_utf8();
            let ch_str = &text[rel..ch_end];
            let font = typst_library::text::families(styles)
                .filter(|f| f.covers().is_none_or(|cov| cov.is_match(ch_str)))
                .find_map(|f| {
                    let id = book.select(f.as_str(), variant)?;
                    let font = world.font(id)?;
                    let inst = font.instantiate(variant, size, &variations);
                    let gid = inst.ttf().glyph_index(c)?;
                    Some((inst, gid))
                })
                .unwrap_or_else(|| panic!("no glyph for {c:?}"));
            let x_advance = font.0.x_advance(font.1.0).unwrap_or(Em::one());
            glyphs.push(ShapedGlyph {
                font: font.0,
                glyph_id: font.1.0,
                x_advance,
                x_offset: Em::zero(),
                y_offset,
                size,
                adjustability: Adjustability::default(),
                range: base + rel..base + ch_end,
                safe_to_break: true,
                c,
                is_justifiable: false,
                script: c.script(),
            });
        }
        ShapedText {
            base,
            text,
            dir: Dir::LTR,
            lang: Lang::CHINESE,
            region: None,
            styles,
            variant,
            glyphs: Glyphs::from_vec(glyphs),
        }
    }

    fn commit_items<'a>(
        world: &DecoTestWorld,
        full_text: &'a str,
        items: Vec<Item<'a>>,
    ) -> (Frame, Vec<LineSegment>) {
        let introspector = EmptyIntrospector;
        let traced = Traced::default();
        let mut sink = Sink::new();
        let mut engine = Engine {
            world: (world as &dyn World).track(),
            introspector: Protected::new(
                (&introspector as &dyn typst_library::introspection::Introspector)
                    .track(),
            ),
            traced: traced.track(),
            sink: sink.track_mut(),
            route: Route::default(),
            library: world.library(),
        };

        let mut line = InlineLine::empty();
        for (idx, item) in items.into_iter().enumerate() {
            line.width += item.natural_width();
            line.items.push(item, LogicalIndex::from_item_index(idx));
        }

        let config = Config {
            justify: false,
            linebreaks: Linebreaks::Simple,
            first_line_indent: Abs::zero(),
            hanging_indent: Abs::zero(),
            align: typst_library::layout::FixedAlignment::Start,
            font_size: Abs::pt(12.0),
            dir: Dir::LTR,
            hyphenate: None,
            lang: Some(Lang::CHINESE),
            fallback: true,
            cjk_latin_spacing: false,
            costs: typst_library::text::Costs::default(),
            justification_limits: typst_library::model::JustificationLimits::default(),
            numbering_marker: None,
        };
        let prep = Preparation {
            text: full_text,
            config: &config,
            bidi: None,
            items: Vec::new(),
            indices: Vec::new(),
            spans: SpanMapper::new(),
            linebreaks: Vec::new(),
            grapheme_boundaries: Vec::new(),
        };
        let mut locator = Locator::root().split();
        let frame =
            commit(&mut engine, &prep, &line, line.width, Abs::pt(500.0), &mut locator)
                .unwrap();
        let mut segs = Vec::new();
        collect_line_segments(&frame, Point::zero(), &mut segs);
        segs.sort_by(|a, b| a.x0.total_cmp(&b.x0));
        (frame, segs)
    }

    #[test]
    fn cjk_underline_skips_evade_clears_bottom_and_floors_thin_stroke() {
        let world = DecoTestWorld::new();
        let styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let text = "中文排版あ한，（）";
        let shaped = shape_run(&world, 0, text, StyleChain::new(&styles), Em::zero());
        let expected_width = shaped.width().to_pt();
        let (frame, segs) = commit_items(&world, text, vec![Item::Text(shaped)]);

        assert_eq!(
            segs.len(),
            1,
            "CJK underline must be one continuous segment: {segs:?}"
        );
        assert!((segs[0].x0 - 0.0).abs() < 1e-3);
        assert!((segs[0].x1 - expected_width).abs() < 1e-3);
        let offset = segs[0].y - frame.baseline().to_pt();
        // glyph bottom (0.18em) + half floored stroke (0.025em) + gap (0.05em) = 0.255em >= 0.25em floor.
        assert!(
            (offset - 0.255 * 12.0).abs() < 1e-3,
            "expected CJK offset 0.255em (3.06pt), got {offset:.4}pt"
        );
        assert!(
            (segs[0].thickness - 0.05 * 12.0).abs() < 1e-3,
            "expected CJK thickness floor 0.05em (0.6pt), got {:.4}pt",
            segs[0].thickness
        );
    }

    #[test]
    fn deep_cjk_font_lowers_offset_past_floor_and_preserves_healthy_thickness() {
        let world = DecoTestWorld::new();
        let styles = make_styles(
            vec![FontFamily::new("MockDeepCJK")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let text = "中文";
        let shaped = shape_run(&world, 0, text, StyleChain::new(&styles), Em::zero());
        let (frame, segs) = commit_items(&world, text, vec![Item::Text(shaped)]);

        assert_eq!(segs.len(), 1);
        let offset = segs[0].y - frame.baseline().to_pt();
        // glyph bottom (0.24em) + half thickness (0.029em) + clearance (0.05em) = 0.319em.
        assert!(
            (offset - 0.319 * 12.0).abs() < 1e-3,
            "expected deep CJK offset 0.319em, got {offset:.4}pt"
        );
        assert!(
            (segs[0].thickness - 0.058 * 12.0).abs() < 1e-3,
            "healthy CJK thickness 0.058em must be preserved, got {:.4}pt",
            segs[0].thickness
        );
    }

    #[test]
    fn cross_run_mixed_cjk_latin_bold_unifies_metrics_across_tags_and_order() {
        let world = DecoTestWorld::new();
        let mixed_families = vec![
            FontFamily::with_coverage("New Computer Modern", Some(Covers::LatinInCjk)),
            FontFamily::new("MockSongti"),
        ];
        let reg_styles = make_styles(
            mixed_families.clone(),
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let bold_styles = make_styles(
            mixed_families,
            12.0,
            700,
            None,
            vec![default_underline_deco()],
            false,
        );

        let full = "中文Test粗体Bold";
        let run1 = shape_run(&world, 0, "中文", StyleChain::new(&reg_styles), Em::zero());
        let run2 = shape_run(&world, 6, "Test", StyleChain::new(&reg_styles), Em::zero());
        let run3 =
            shape_run(&world, 10, "粗体", StyleChain::new(&bold_styles), Em::zero());
        let run4 =
            shape_run(&world, 16, "Bold", StyleChain::new(&bold_styles), Em::zero());
        let dummy_tag = Tag::Start(
            TextElem::packed(""),
            TagFlags { introspectable: false, tagged: false },
        );

        let (frame, segs) = commit_items(
            &world,
            full,
            vec![
                Item::Text(run1),
                Item::Text(run2),
                Item::Tag(&dummy_tag),
                Item::Text(run3),
                Item::Text(run4),
            ],
        );

        assert!(segs.len() >= 4);
        let first_y = segs[0].y;
        let first_thick = segs[0].thickness;
        for seg in &segs {
            assert!((seg.y - first_y).abs() < 1e-3, "stair-step: {segs:?}");
            assert!(
                (seg.thickness - first_thick).abs() < 1e-3,
                "thickness jump: {segs:?}"
            );
        }
        for pair in segs.windows(2) {
            assert!(
                (pair[1].x0 - pair[0].x1).abs() < 1e-3,
                "gap between adjacent runs: {segs:?}"
            );
        }
        assert!((first_y - frame.baseline().to_pt() - 0.255 * 12.0).abs() < 1e-3);
        assert!((first_thick - 0.05 * 12.0).abs() < 1e-3);

        // Order-independence for all-bold mixed runs: CJK+Latin vs Latin+CJK.
        let r_a1 =
            shape_run(&world, 0, "粗体", StyleChain::new(&bold_styles), Em::zero());
        let r_a2 =
            shape_run(&world, 6, "Bold", StyleChain::new(&bold_styles), Em::zero());
        let (f_a, s_a) =
            commit_items(&world, "粗体Bold", vec![Item::Text(r_a1), Item::Text(r_a2)]);

        let r_b1 =
            shape_run(&world, 0, "Bold", StyleChain::new(&bold_styles), Em::zero());
        let r_b2 =
            shape_run(&world, 4, "粗体", StyleChain::new(&bold_styles), Em::zero());
        let (f_b, s_b) =
            commit_items(&world, "Bold粗体", vec![Item::Text(r_b1), Item::Text(r_b2)]);

        assert!(
            ((s_a[0].y - f_a.baseline().to_pt()) - (s_b[0].y - f_b.baseline().to_pt()))
                .abs()
                < 1e-3
        );
        assert!((s_a[0].thickness - s_b[0].thickness).abs() < 1e-3);
    }

    #[test]
    fn explicit_offset_stroke_and_colored_fill_are_respected() {
        let world = DecoTestWorld::new();
        let explicit_deco = Decoration {
            line: DecoLine::Underline {
                stroke: Stroke {
                    thickness: Smart::Custom(Abs::pt(0.055 * 12.0)),
                    ..Stroke::default()
                },
                offset: Smart::Custom(Abs::pt(0.54 * 12.0)),
                evade: false,
                background: false,
            },
            extent: Abs::zero(),
        };
        let red = Color::from_u8(230, 0, 18, 255);
        let styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            Some(red.clone()),
            vec![explicit_deco],
            false,
        );
        let shaped = shape_run(&world, 0, "中文", StyleChain::new(&styles), Em::zero());
        let (frame, segs) = commit_items(&world, "中文", vec![Item::Text(shaped)]);

        assert_eq!(segs.len(), 1);
        assert!((segs[0].y - frame.baseline().to_pt() - 0.54 * 12.0).abs() < 1e-3);
        assert!((segs[0].thickness - 0.055 * 12.0).abs() < 1e-3);
        assert_eq!(segs[0].paint, Paint::Solid(red));

        // Explicit shallow offset with evade: true still skips CJK contour fragmentation.
        let shallow_deco = Decoration {
            line: DecoLine::Underline {
                stroke: Stroke::default(),
                offset: Smart::Custom(Abs::pt(0.133 * 12.0)),
                evade: true,
                background: false,
            },
            extent: Abs::zero(),
        };
        let shallow_styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![shallow_deco],
            false,
        );
        let shaped2 = shape_run(
            &world,
            0,
            "中文排版",
            StyleChain::new(&shallow_styles),
            Em::zero(),
        );
        let (frame2, segs2) = commit_items(&world, "中文排版", vec![Item::Text(shaped2)]);
        assert_eq!(segs2.len(), 1, "CJK must not evade even at shallow explicit offset");
        assert!((segs2[0].y - frame2.baseline().to_pt() - 0.133 * 12.0).abs() < 1e-3);
    }

    #[test]
    fn pure_western_preserves_descender_evade_and_unifies_multi_weight_runs() {
        let world = DecoTestWorld::new();
        let lib_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let text = "Running gjpqy wolves";
        let shaped = shape_run(&world, 0, text, StyleChain::new(&lib_styles), Em::zero());
        let (frame, segs) = commit_items(&world, text, vec![Item::Text(shaped)]);

        assert!(
            segs.len() >= 2 && segs.windows(2).any(|w| w[1].x0 - w[0].x1 > 0.5),
            "pure Western descenders must keep upstream evade gaps: {segs:?}"
        );
        let offset = segs[0].y - frame.baseline().to_pt();
        assert!(
            (offset - 0.078 * 12.0).abs() < 1e-2,
            "Libertinus Serif must keep native 0.078em offset, got {offset:.4}pt"
        );
        assert!(
            (segs[0].thickness - 0.04 * 12.0).abs() < 1e-2,
            "Libertinus Serif must keep native 0.04em thickness, got {:.4}pt",
            segs[0].thickness
        );

        // Pure Western Regular + Bold (NewCM10: 0.04em reg vs 0.06em bold, -0.126 vs -0.116).
        let ncm_reg = make_styles(
            vec![FontFamily::new("New Computer Modern")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let ncm_bold = make_styles(
            vec![FontFamily::new("New Computer Modern")],
            12.0,
            700,
            None,
            vec![default_underline_deco()],
            false,
        );
        let r1 = shape_run(&world, 0, "Hello ", StyleChain::new(&ncm_reg), Em::zero());
        let r2 = shape_run(&world, 6, "World", StyleChain::new(&ncm_bold), Em::zero());
        let (f2, s2) =
            commit_items(&world, "Hello World", vec![Item::Text(r1), Item::Text(r2)]);
        assert_eq!(s2.len(), 2);
        assert!((s2[0].y - s2[1].y).abs() < 1e-3);
        assert!((s2[0].thickness - s2[1].thickness).abs() < 1e-3);
        assert!((s2[0].y - f2.baseline().to_pt() - 0.126 * 12.0).abs() < 1e-2);
        assert!((s2[0].thickness - 0.04 * 12.0).abs() < 1e-2);
    }

    #[test]
    fn separate_underlines_and_shifted_superscripts_do_not_bleed_metrics() {
        let world = DecoTestWorld::new();
        let cjk_ul = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let plain_space = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![],
            false,
        );
        let west_ul = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );

        let full = "中文 gjpqy";
        let r1 = shape_run(&world, 0, "中文", StyleChain::new(&cjk_ul), Em::zero());
        let r2 = shape_run(&world, 6, " ", StyleChain::new(&plain_space), Em::zero());
        let r3 = shape_run(&world, 7, "gjpqy", StyleChain::new(&west_ul), Em::zero());
        let (frame, segs) = commit_items(
            &world,
            full,
            vec![Item::Text(r1), Item::Text(r2), Item::Text(r3)],
        );

        let baseline = frame.baseline().to_pt();
        assert!((segs[0].y - baseline - 0.255 * 12.0).abs() < 1e-2);
        assert!(
            segs[1..].iter().all(|s| (s.y - baseline - 0.078 * 12.0).abs() < 1e-2),
            "separate Western underline must stay at native 0.078em: {segs:?}"
        );

        // Superscript with TextElem::shift_settings keeps its own vertical plane.
        let mut sup_ul = west_ul.clone();
        sup_ul.set(
            TextElem::shift_settings,
            Some(ShiftSettings {
                typographic: false,
                shift: Smart::Custom(Em::new(0.4)),
                size: Smart::Auto,
                kind: ScriptKind::Super,
            }),
        );
        let r_base = shape_run(&world, 0, "中文", StyleChain::new(&cjk_ul), Em::zero());
        let r_sup = shape_run(&world, 6, "4", StyleChain::new(&sup_ul), Em::new(0.4));
        let (f_sup, s_sup) =
            commit_items(&world, "中文4", vec![Item::Text(r_base), Item::Text(r_sup)]);
        assert_eq!(s_sup.len(), 2);
        assert!(
            s_sup[1].y < s_sup[0].y - 3.0,
            "raised superscript underline must stay raised above baseline underline: {s_sup:?}"
        );
        let _ = f_sup;
    }

    #[test]
    fn narrow_unobstructed_latin_run_between_cjk_runs_is_not_dropped() {
        let world = DecoTestWorld::new();
        let mixed_families = vec![
            FontFamily::with_coverage("Libertinus Serif", Some(Covers::LatinInCjk)),
            FontFamily::new("MockSongti"),
        ];
        let styles = make_styles(
            mixed_families,
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        // "'" is very narrow in serif fonts (~0.18em) and "." / "'" sits between two CJK runs.
        let full = "中文'排版";
        let shaped = shape_run(&world, 0, full, StyleChain::new(&styles), Em::zero());
        let expected_w = shaped.width().to_pt();
        let (_, segs) = commit_items(&world, full, vec![Item::Text(shaped)]);

        assert!(segs.len() >= 3);
        let mut end = segs[0].x1;
        for seg in &segs[1..] {
            assert!(
                (seg.x0 - end).abs() < 1e-3,
                "narrow unobstructed run must not leave a gap: {segs:?}"
            );
            end = seg.x1;
        }
        assert!((end - expected_w).abs() < 1e-3);
    }

    #[test]
    fn extent_applies_only_to_outer_span_edges_and_hidden_or_trimmed_runs_stay_clean() {
        let world = DecoTestWorld::new();
        let extent_deco = Decoration {
            line: DecoLine::Underline {
                stroke: Stroke::default(),
                offset: Smart::Auto,
                evade: true,
                background: false,
            },
            extent: Abs::pt(2.0),
        };
        let mixed = vec![
            FontFamily::with_coverage("Libertinus Serif", Some(Covers::LatinInCjk)),
            FontFamily::new("MockSongti"),
        ];
        let s_ext =
            make_styles(mixed.clone(), 12.0, 400, None, vec![extent_deco.clone()], false);
        let r1 = shape_run(&world, 0, "中文", StyleChain::new(&s_ext), Em::zero());
        let r2 = shape_run(&world, 6, "Test", StyleChain::new(&s_ext), Em::zero());
        let total_w = (r1.width() + r2.width()).to_pt();
        let (_, segs) =
            commit_items(&world, "中文Test", vec![Item::Text(r1), Item::Text(r2)]);

        assert_eq!(segs.len(), 2);
        // Left edge extends by -2pt, interior seam touches cleanly with zero overlap, right edge extends by +2pt.
        assert!((segs[0].x0 - (-2.0)).abs() < 1e-3, "left extent: {segs:?}");
        assert!(
            (segs[0].x1 - segs[1].x0).abs() < 1e-3,
            "interior seam must not overlap: {segs:?}"
        );
        assert!((segs[1].x1 - (total_w + 2.0)).abs() < 1e-3, "right extent: {segs:?}");

        // Hidden run in the middle breaks the span and emits no underline.
        let s_cjk = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let s_hidden = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            true,
        );
        let s_west = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let rh1 = shape_run(&world, 0, "中文", StyleChain::new(&s_cjk), Em::zero());
        let rh2 = shape_run(&world, 6, "hide", StyleChain::new(&s_hidden), Em::zero());
        let rh3 = shape_run(&world, 10, "gjpqy", StyleChain::new(&s_west), Em::zero());
        let (fh, sh) = commit_items(
            &world,
            "中文hidegjpqy",
            vec![Item::Text(rh1), Item::Text(rh2), Item::Text(rh3)],
        );
        let bl = fh.baseline().to_pt();
        assert!((sh[0].y - bl - 0.255 * 12.0).abs() < 1e-2);
        assert!(
            sh[1..].iter().all(|s| (s.y - bl - 0.078 * 12.0).abs() < 1e-2),
            "hidden run must break span so Western run keeps native 0.078em: {sh:?}"
        );

        // Fully trimmed trailing whitespace with positive extent emits no phantom segment.
        let mut trimmed =
            shape_run(&world, 0, "   ", StyleChain::new(&s_ext), Em::zero());
        trimmed.glyphs.trim(|g| g.c == ' ');
        assert!(trimmed.glyphs.is_empty());
        let (_, st) = commit_items(&world, "   ", vec![Item::Text(trimmed)]);
        assert!(st.is_empty(), "trimmed whitespace must not emit underline: {st:?}");
    }

    #[test]
    fn nested_underlines_track_independently_and_baseline_shift_stays_aligned() {
        let world = DecoTestWorld::new();
        let outer = Decoration {
            line: DecoLine::Underline {
                stroke: Stroke {
                    paint: Smart::Custom(Paint::Solid(Color::from_u8(0, 128, 255, 255))),
                    thickness: Smart::Custom(Abs::pt(2.0)),
                    ..Stroke::default()
                },
                offset: Smart::Auto,
                evade: false,
                background: false,
            },
            extent: Abs::zero(),
        };
        let inner = default_underline_deco();

        let s_both = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![outer.clone(), inner],
            false,
        );
        let mut s_outer_shifted = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![outer],
            false,
        );
        s_outer_shifted.set(TextElem::baseline, Abs::pt(-2.0).into());

        let r1 = shape_run(&world, 0, "中文", StyleChain::new(&s_both), Em::zero());
        let r2 =
            shape_run(&world, 6, "Test", StyleChain::new(&s_outer_shifted), Em::zero());
        let (frame, segs) =
            commit_items(&world, "中文Test", vec![Item::Text(r1), Item::Text(r2)]);

        // Expect 2 outer segments (thickness 2.0pt, unified y=baseline+0.25em) + 1 inner segment (0.6pt).
        let outer_segs: Vec<&LineSegment> =
            segs.iter().filter(|s| (s.thickness - 2.0).abs() < 1e-3).collect();
        let inner_segs: Vec<&LineSegment> =
            segs.iter().filter(|s| (s.thickness - 0.6).abs() < 1e-3).collect();
        assert_eq!(outer_segs.len(), 2, "outer must span both runs: {segs:?}");
        assert_eq!(inner_segs.len(), 1, "inner must cover only first run: {segs:?}");
        assert!(
            (outer_segs[0].y - outer_segs[1].y).abs() < 1e-3,
            "outer underline must stay aligned across text(baseline: -2pt): {outer_segs:?}"
        );
        // MockSongti bottom (2.16pt) + half 2.0pt stroke (1.0pt) + 0.05em gap (0.6pt) = 3.76pt.
        assert!((outer_segs[0].y - frame.baseline().to_pt() - 3.76).abs() < 1e-3);
    }

    #[test]
    fn pure_western_mixed_size_preserves_small_run_offset_and_descender_evade() {
        let world = DecoTestWorld::new();
        let small = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let big = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            48.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );

        let full = "Running gjpqy wolves BIG";
        let r1 = shape_run(
            &world,
            0,
            "Running gjpqy wolves ",
            StyleChain::new(&small),
            Em::zero(),
        );
        let r1_width = r1.width().to_pt();
        let r2 = shape_run(&world, 21, "BIG", StyleChain::new(&big), Em::zero());
        let (frame, segs) =
            commit_items(&world, full, vec![Item::Text(r1), Item::Text(r2)]);

        let baseline = frame.baseline().to_pt();
        let small_segs: Vec<&LineSegment> =
            segs.iter().filter(|s| s.x1 <= r1_width + 0.1).collect();
        let big_segs: Vec<&LineSegment> =
            segs.iter().filter(|s| s.x0 >= r1_width - 0.1).collect();

        assert!(
            small_segs.len() >= 3,
            "12pt pure Western descenders must keep evade breaks next to 48pt text: {small_segs:?}"
        );
        let small_covered: f64 = small_segs.iter().map(|s| s.x1 - s.x0).sum();
        assert!(
            small_covered < r1_width - 10.0,
            "12pt pure Western descenders must leave real evade gaps (covered={small_covered:.2}pt, width={r1_width:.2}pt)"
        );
        for seg in &small_segs {
            assert!(
                (seg.y - baseline - 0.078 * 12.0).abs() < 1e-2,
                "12pt run must keep its own 0.078em offset instead of 48pt offset: {seg:?}"
            );
        }
        assert_eq!(big_segs.len(), 1);
        assert!(
            (big_segs[0].y - baseline - 0.078 * 48.0).abs() < 0.05,
            "48pt run must keep its own 0.078em * 48pt offset: {big_segs:?}"
        );
    }

    #[test]
    fn shifted_cjk_baseline_and_thick_explicit_stroke_clear_glyph_bottom() {
        let world = DecoTestWorld::new();
        let base_cjk = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let mut shifted_cjk = base_cjk.clone();
        shifted_cjk.set(TextElem::baseline, Abs::pt(4.0).into());

        let r1 = shape_run(&world, 0, "中文", StyleChain::new(&base_cjk), Em::zero());
        let r2 = shape_run(&world, 6, "中文", StyleChain::new(&shifted_cjk), Em::zero());
        let r3 = shape_run(&world, 12, "中文", StyleChain::new(&base_cjk), Em::zero());
        let (frame, segs) = commit_items(
            &world,
            "中文中文中文",
            vec![Item::Text(r1), Item::Text(r2), Item::Text(r3)],
        );

        assert_eq!(segs.len(), 3);
        let baseline = frame.baseline().to_pt();
        // Lowered glyph bottom = 4.0 + 2.16 = 6.16pt; half stroke = 0.3pt; gap = 0.6pt -> 7.06pt.
        for seg in &segs {
            assert!(
                (seg.y - baseline - 7.06).abs() < 1e-2,
                "shifted CJK span must align below lowered glyph bottom (7.06pt): {segs:?}"
            );
            assert!(
                seg.y - seg.thickness / 2.0 > baseline + 6.16 + 0.5,
                "stroke top edge must stay strictly below lowered CJK glyph bottom: {seg:?}"
            );
        }

        // Thick explicit stroke with offset: auto must also keep stroke top edge below CJK bottom.
        let thick_deco = Decoration {
            line: DecoLine::Underline {
                stroke: Stroke {
                    thickness: Smart::Custom(Abs::pt(3.0)),
                    ..Stroke::default()
                },
                offset: Smart::Auto,
                evade: true,
                background: false,
            },
            extent: Abs::zero(),
        };
        let thick_styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![thick_deco],
            false,
        );
        let rt = shape_run(&world, 0, "中文", StyleChain::new(&thick_styles), Em::zero());
        let (ft, st) = commit_items(&world, "中文", vec![Item::Text(rt)]);
        assert_eq!(st.len(), 1);
        let thick_offset = st[0].y - ft.baseline().to_pt();
        // glyph bottom (2.16pt) + half 3.0pt stroke (1.5pt) + 0.05em gap (0.6pt) = 4.26pt.
        assert!(
            (thick_offset - 4.26).abs() < 1e-2,
            "thick auto-offset CJK underline must clear half stroke: got {thick_offset:.4}pt"
        );
        assert!(thick_offset - st[0].thickness / 2.0 >= 2.16 + 0.59);
    }

    #[test]
    fn zero_width_combining_mark_and_gpos_y_offset_preserve_span_unification() {
        let world = DecoTestWorld::new();
        let cjk_styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );
        let latin_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![default_underline_deco()],
            false,
        );

        let full = "中文\u{0301}aLatin";
        let r1 = shape_run(&world, 0, "中文", StyleChain::new(&cjk_styles), Em::zero());
        // Simulate a zero-width combining diacritic with HarfBuzz GPOS y_offset != 0
        // followed by a non-zero-width cursive glyph also carrying a GPOS y_offset
        // (with TextElem::shift_settings == None).
        let mut r2 = shape_run(
            &world,
            6,
            "\u{0301}",
            StyleChain::new(&latin_styles),
            Em::new(0.25),
        );
        for g in r2.glyphs.to_mut() {
            g.x_advance = Em::zero();
        }
        let r3 = shape_run(&world, 8, "a", StyleChain::new(&latin_styles), Em::new(0.15));
        let r4 =
            shape_run(&world, 9, "Latin", StyleChain::new(&latin_styles), Em::zero());

        let (frame, segs) = commit_items(
            &world,
            full,
            vec![Item::Text(r1), Item::Text(r2), Item::Text(r3), Item::Text(r4)],
        );

        assert_eq!(
            segs.len(),
            3,
            "zero-width mark emits no segment and must not split the span: {segs:?}"
        );
        let baseline = frame.baseline().to_pt();
        for seg in &segs {
            assert!(
                (seg.y - baseline - 0.255 * 12.0).abs() < 1e-2,
                "all runs across zero-width mark and GPOS y_offset must share one y: {segs:?}"
            );
            assert!(
                (seg.thickness - 0.05 * 12.0).abs() < 1e-2,
                "all runs must share unified thickness: {segs:?}"
            );
        }
        for pair in segs.windows(2) {
            assert!(
                (pair[1].x0 - pair[0].x1).abs() < 1e-2,
                "segments across GPOS marks must stay contiguous: {segs:?}"
            );
        }
    }

    #[test]
    fn negative_extent_propagates_remainder_across_short_edge_runs() {
        let world = DecoTestWorld::new();
        let neg_ext_deco = Decoration {
            line: DecoLine::Underline {
                stroke: Stroke::default(),
                offset: Smart::Auto,
                evade: false,
                background: false,
            },
            extent: Abs::pt(-7.0),
        };
        let reg = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![neg_ext_deco.clone()],
            false,
        );
        let bold = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            700,
            None,
            vec![neg_ext_deco],
            false,
        );

        let full = "iautomaticallyi";
        let r1 = shape_run(&world, 0, "i", StyleChain::new(&reg), Em::zero());
        let r2 =
            shape_run(&world, 1, "automatically", StyleChain::new(&bold), Em::zero());
        let r3 = shape_run(&world, 14, "i", StyleChain::new(&reg), Em::zero());
        let total_w = (r1.width() + r2.width() + r3.width()).to_pt();
        assert!(r1.width().to_pt() < 7.0 && r3.width().to_pt() < 7.0);

        let (_, segs) = commit_items(
            &world,
            full,
            vec![Item::Text(r1), Item::Text(r2), Item::Text(r3)],
        );

        assert_eq!(segs.len(), 1, "short edge runs should be fully trimmed: {segs:?}");
        assert!(
            (segs[0].x0 - 7.0).abs() < 1e-2,
            "left trim must propagate full 7pt into middle run: {segs:?}"
        );
        assert!(
            ((total_w - segs[0].x1) - 7.0).abs() < 1e-2,
            "right trim must propagate full 7pt into middle run: {segs:?}"
        );
    }

    #[test]
    fn overline_narrow_unobstructed_run_keeps_upstream_min_width_filter() {
        let world = DecoTestWorld::new();
        let overline_deco = Decoration {
            line: DecoLine::Overline {
                stroke: Stroke::default(),
                offset: Smart::Custom(Abs::pt(-12.0)),
                evade: true,
                background: false,
            },
            extent: Abs::pt(-1.0),
        };
        let styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![overline_deco],
            false,
        );
        // "i" is ~3.3pt wide; extent -1pt leaves ~1.3pt < min_width (0.162 * 12 = 1.944pt).
        let run = shape_run(&world, 0, "i", StyleChain::new(&styles), Em::zero());
        let (_, segs) = commit_items(&world, "i", vec![Item::Text(run)]);
        assert!(
            segs.is_empty(),
            "narrow unobstructed overline below min_width must remain filtered like upstream: {segs:?}"
        );
    }

    #[test]
    fn pure_western_mixed_size_applies_positive_and_negative_extent_once_at_outer_edges()
    {
        let world = DecoTestWorld::new();
        for extent_pt in [-4.0, 2.0] {
            let deco = Decoration {
                line: DecoLine::Underline {
                    stroke: Stroke {
                        thickness: Smart::Custom(Abs::pt(1.0)),
                        ..Stroke::default()
                    },
                    offset: Smart::Custom(Abs::pt(2.0)),
                    evade: false,
                    background: false,
                },
                extent: Abs::pt(extent_pt),
            };
            let s12 = make_styles(
                vec![FontFamily::new("Libertinus Serif")],
                12.0,
                400,
                None,
                vec![deco.clone()],
                false,
            );
            let s14 = make_styles(
                vec![FontFamily::new("Libertinus Serif")],
                14.0,
                400,
                None,
                vec![deco],
                false,
            );
            let r1 = shape_run(&world, 0, "a", StyleChain::new(&s12), Em::zero());
            let r2 = shape_run(&world, 1, "b", StyleChain::new(&s14), Em::zero());
            let total_w = (r1.width() + r2.width()).to_pt();
            let (_, segs) =
                commit_items(&world, "ab", vec![Item::Text(r1), Item::Text(r2)]);

            assert_eq!(
                segs.len(),
                2,
                "mixed-size span with extent={extent_pt}pt must emit 2 touching segments: {segs:?}"
            );
            assert!(
                (segs[0].x0 - (-extent_pt)).abs() < 1e-2,
                "left outer edge must shift by {}pt: {segs:?}",
                -extent_pt
            );
            assert!(
                (segs[0].x1 - segs[1].x0).abs() < 1e-2,
                "interior size boundary must touch cleanly without overlap or gap: {segs:?}"
            );
            assert!(
                (segs[1].x1 - (total_w + extent_pt)).abs() < 1e-2,
                "right outer edge must shift by {extent_pt}pt: {segs:?}"
            );
            assert!((segs[0].y - segs[1].y).abs() < 1e-3);
        }
    }

    #[derive(Debug, Clone)]
    struct CurveMark {
        center_x: f64,
        center_y: f64,
        top_y: f64,
        bottom_y: f64,
        width: f64,
        height: f64,
        fill: Option<Paint>,
        stroke_paint: Option<Paint>,
        skewed: bool,
    }

    fn collect_curve_marks(
        frame: &Frame,
        origin: Point,
        inherited_skew: bool,
        out: &mut Vec<CurveMark>,
    ) {
        for (pos, item) in frame.items() {
            let next = origin + *pos;
            match item {
                FrameItem::Group(group) => {
                    let next_skew =
                        inherited_skew || group.transform.kx.get().abs() > 0.1;
                    collect_curve_marks(&group.frame, next, next_skew, out);
                }
                FrameItem::Shape(shape, _) => {
                    if let Geometry::Curve(curve) = &shape.geometry {
                        let bbox = curve.bbox(shape.stroke.as_ref());
                        let min_x = next.x.to_pt() + bbox.min.x.to_pt();
                        let max_x = next.x.to_pt() + bbox.max.x.to_pt();
                        let min_y = next.y.to_pt() + bbox.min.y.to_pt();
                        let max_y = next.y.to_pt() + bbox.max.y.to_pt();
                        out.push(CurveMark {
                            center_x: (min_x + max_x) / 2.0,
                            center_y: (min_y + max_y) / 2.0,
                            top_y: min_y,
                            bottom_y: max_y,
                            width: max_x - min_x,
                            height: max_y - min_y,
                            fill: shape.fill.clone(),
                            stroke_paint: shape.stroke.as_ref().map(|s| s.paint.clone()),
                            skewed: inherited_skew,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    fn default_emphasis_deco() -> Decoration {
        Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Auto,
                position: Smart::Auto,
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        }
    }

    #[test]
    fn emphasis_mark_language_defaults_styles_filtering_and_fill_override() {
        let world = DecoTestWorld::new();

        // 1) zh default -> bottom filled dots; skips punctuation and spaces.
        let red = Color::from_u8(0xCC, 0x00, 0x00, 0xFF);
        let zh_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            Some(red.clone()),
            vec![default_emphasis_deco()],
            false,
        );
        let run = shape_run(&world, 0, "A, 2g!", StyleChain::new(&zh_styles), Em::zero());
        let (frame, _) = commit_items(&world, "A, 2g!", vec![Item::Text(run)]);
        let baseline = frame.baseline().to_pt();
        let mut marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut marks);
        assert_eq!(
            marks.len(),
            3,
            "expected 3 marks for A, 2, g (skipping , space !): {marks:?}"
        );
        for m in &marks {
            assert!(
                (m.top_y - (baseline + 0.34 * 12.0)).abs() < 0.05,
                "zh bottom dot top expected at baseline + 0.34em ({:.2}pt), got {:.2}pt",
                baseline + 0.34 * 12.0,
                m.top_y
            );
            assert!(m.fill.is_some() && m.stroke_paint.is_none());
            assert_eq!(m.fill, Some(Paint::Solid(red.clone())));
        }

        // 2) ja default -> top filled sesame; en default -> top filled dot.
        for (lang, expect_sesame) in [(Lang::JAPANESE, true), (Lang::ENGLISH, false)] {
            let styles = make_styles(
                vec![FontFamily::new("Libertinus Serif")],
                12.0,
                400,
                None,
                vec![default_emphasis_deco()],
                false,
            );
            let mut run =
                shape_run(&world, 0, "ab", StyleChain::new(&styles), Em::zero());
            run.lang = lang;
            let (frame, _) = commit_items(&world, "ab", vec![Item::Text(run)]);
            let baseline = frame.baseline().to_pt();
            let mut marks = Vec::new();
            collect_curve_marks(&frame, Point::zero(), false, &mut marks);
            assert_eq!(marks.len(), 2);
            for m in &marks {
                assert!(
                    (m.bottom_y - (baseline - 0.86 * 12.0)).abs() < 0.12,
                    "top mark bottom expected near baseline - 0.86em: {m:?} (baseline={baseline})"
                );
                if expect_sesame {
                    assert!(
                        m.height > m.width * 1.2,
                        "sesame should be taller than wide: {m:?}"
                    );
                } else {
                    assert!(
                        (m.height - m.width).abs() < 0.05,
                        "dot should be circular: {m:?}"
                    );
                }
            }
        }

        // 3) All 6 styles (filled vs open), explicit fill, and explicit offset.
        let blue = Paint::Solid(Color::from_u8(0x00, 0x33, 0xE6, 0xFF));
        for (style, is_open) in [
            (EmphasisMarkStyle::Dot, false),
            (EmphasisMarkStyle::OpenDot, true),
            (EmphasisMarkStyle::Circle, false),
            (EmphasisMarkStyle::OpenCircle, true),
            (EmphasisMarkStyle::Sesame, false),
            (EmphasisMarkStyle::OpenSesame, true),
        ] {
            let deco = Decoration {
                line: DecoLine::EmphasisMark {
                    style: Smart::Custom(Some(style)),
                    position: Smart::Custom(OuterVAlignment::Bottom),
                    offset: Smart::Custom(Abs::pt(6.0)),
                    fill: Smart::Custom(blue.clone()),
                },
                extent: Abs::zero(),
            };
            let styles = make_styles(
                vec![FontFamily::new("Libertinus Serif")],
                12.0,
                400,
                None,
                vec![deco],
                false,
            );
            let run = shape_run(&world, 0, "X", StyleChain::new(&styles), Em::zero());
            let (frame, _) = commit_items(&world, "X", vec![Item::Text(run)]);
            let baseline = frame.baseline().to_pt();
            let mut marks = Vec::new();
            collect_curve_marks(&frame, Point::zero(), false, &mut marks);
            assert_eq!(marks.len(), 1, "style={style:?}");
            let m = &marks[0];
            assert!(
                (m.center_y - (baseline + 6.0)).abs() < 0.15,
                "explicit offset 6pt center mismatch for {style:?}: got {:.2} vs {:.2}",
                m.center_y,
                baseline + 6.0
            );
            if is_open {
                assert!(m.fill.is_none() && m.stroke_paint.as_ref() == Some(&blue));
            } else {
                assert!(m.fill.as_ref() == Some(&blue) && m.stroke_paint.is_none());
            }
        }
    }

    #[test]
    fn emphasis_mark_nesting_suppression_dual_position_and_unskewed_italic() {
        let world = DecoTestWorld::new();
        let dot_bottom = default_emphasis_deco();
        let open_circle_bottom = Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(Some(EmphasisMarkStyle::OpenCircle)),
                position: Smart::Custom(OuterVAlignment::Bottom),
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        };
        let sesame_top = Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(Some(EmphasisMarkStyle::Sesame)),
                position: Smart::Custom(OuterVAlignment::Top),
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        };

        // Nested same-position overrides instead of double-drawing.
        let nested_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![dot_bottom.clone(), open_circle_bottom.clone()],
            false,
        );
        let run = shape_run(&world, 0, "A", StyleChain::new(&nested_styles), Em::zero());
        let (frame, _) = commit_items(&world, "A", vec![Item::Text(run)]);
        let mut marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut marks);
        assert_eq!(marks.len(), 1);
        assert!(marks[0].stroke_paint.is_some() && marks[0].fill.is_none());

        // Dual top + bottom renders both; suppressing only bottom keeps top.
        let dual_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![dot_bottom.clone(), sesame_top.clone()],
            false,
        );
        let run = shape_run(&world, 0, "A", StyleChain::new(&dual_styles), Em::zero());
        let (frame, _) = commit_items(&world, "A", vec![Item::Text(run)]);
        let mut dual_marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut dual_marks);
        assert_eq!(dual_marks.len(), 2);

        let clear_bottom = Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(None),
                position: Smart::Custom(OuterVAlignment::Bottom),
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        };
        let partial_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![dot_bottom.clone(), sesame_top.clone(), clear_bottom],
            false,
        );
        let run = shape_run(&world, 0, "A", StyleChain::new(&partial_styles), Em::zero());
        let (frame, _) = commit_items(&world, "A", vec![Item::Text(run)]);
        let mut partial_marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut partial_marks);
        assert_eq!(partial_marks.len(), 1);
        assert!(partial_marks[0].center_y < frame.baseline().to_pt());

        // Full suppression clears both top and bottom; re-enabling inside works.
        let clear_all_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![dot_bottom.clone(), sesame_top, Decoration::suppress_emphasis_mark()],
            false,
        );
        let run =
            shape_run(&world, 0, "A", StyleChain::new(&clear_all_styles), Em::zero());
        let (frame, _) = commit_items(&world, "A", vec![Item::Text(run)]);
        let mut empty_marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut empty_marks);
        assert!(empty_marks.is_empty());

        // Synthetic italic skew must not skew emphasis marks.
        let mut italic_styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![dot_bottom],
            false,
        );
        italic_styles.set(TextElem::style, typst_library::text::FontStyle::Italic);
        italic_styles
            .set(TextElem::synthesize, typst_library::text::TextSynthesize::AUTO);
        let run = shape_run(&world, 0, "中", StyleChain::new(&italic_styles), Em::zero());
        let (frame, _) = commit_items(&world, "中", vec![Item::Text(run)]);
        let mut italic_marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut italic_marks);
        assert_eq!(italic_marks.len(), 1);
        assert!(
            !italic_marks[0].skewed,
            "emphasis marks must never inherit synthetic italic skew"
        );
    }

    #[test]
    fn emphasis_mark_coordinates_clreq_underlines_ignores_strike_and_coordinates_overlines()
     {
        let world = DecoTestWorld::new();

        // 1) CLREQ line-first, dot-below across unified mixed-size underline span
        //    (12pt dotted run next to 24pt sibling inside one #underline).
        let ul_deco = default_underline_deco();
        let dot_deco = default_emphasis_deco();
        let s12 = make_styles(
            vec![FontFamily::new("MockSongti"), FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![ul_deco.clone(), dot_deco.clone()],
            false,
        );
        let s24 = make_styles(
            vec![FontFamily::new("MockSongti")],
            24.0,
            400,
            None,
            vec![ul_deco.clone()],
            false,
        );
        let r1 = shape_run(&world, 0, "中A", StyleChain::new(&s12), Em::zero());
        let r2 = shape_run(&world, "中A".len(), "文", StyleChain::new(&s24), Em::zero());
        let (frame, segs) =
            commit_items(&world, "中A文", vec![Item::Text(r1), Item::Text(r2)]);
        let ul_bottom = segs
            .iter()
            .map(|s| s.y + s.thickness / 2.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut marks);
        assert_eq!(marks.len(), 2, "expected 2 dots for 中A: {marks:?}");
        assert!(
            (marks[0].top_y - marks[1].top_y).abs() < 0.02,
            "mixed CJK+Latin dots must share one horizontal line: {marks:?}"
        );
        assert!(
            marks[0].top_y >= ul_bottom + 0.11 * 12.0 - 0.02,
            "CLREQ: dot top ({:.2}pt) must clear 24pt unified underline bottom ({ul_bottom:.2}pt) by 0.11em",
            marks[0].top_y
        );

        // 2) Strikethrough with large downward offset must NOT displace bottom dots.
        let strike_deco = Decoration {
            line: DecoLine::Strikethrough {
                stroke: Stroke {
                    thickness: Smart::Custom(Abs::pt(1.0)),
                    ..Stroke::default()
                },
                offset: Smart::Custom(Abs::pt(18.0)),
                background: false,
            },
            extent: Abs::zero(),
        };
        let plain_styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![dot_deco.clone()],
            false,
        );
        let struck_styles = make_styles(
            vec![FontFamily::new("MockSongti")],
            12.0,
            400,
            None,
            vec![strike_deco, dot_deco.clone()],
            false,
        );
        let (f_plain, _) = commit_items(
            &world,
            "中",
            vec![Item::Text(shape_run(
                &world,
                0,
                "中",
                StyleChain::new(&plain_styles),
                Em::zero(),
            ))],
        );
        let (f_struck, _) = commit_items(
            &world,
            "中",
            vec![Item::Text(shape_run(
                &world,
                0,
                "中",
                StyleChain::new(&struck_styles),
                Em::zero(),
            ))],
        );
        let (mut m_plain, mut m_struck) = (Vec::new(), Vec::new());
        collect_curve_marks(&f_plain, Point::zero(), false, &mut m_plain);
        collect_curve_marks(&f_struck, Point::zero(), false, &mut m_struck);
        assert_eq!(m_plain.len(), 1);
        assert_eq!(m_struck.len(), 1);
        assert!(
            ((m_struck[0].top_y - f_struck.baseline().to_pt())
                - (m_plain[0].top_y - f_plain.baseline().to_pt()))
            .abs()
                < 0.02,
            "strikethrough must never displace emphasis marks"
        );

        // 3) Top emphasis mark clears active overline above it.
        let ov_deco = Decoration {
            line: DecoLine::Overline {
                stroke: Stroke {
                    thickness: Smart::Custom(Abs::pt(2.0)),
                    ..Stroke::default()
                },
                offset: Smart::Custom(Abs::pt(-14.0)),
                evade: false,
                background: false,
            },
            extent: Abs::zero(),
        };
        let top_dot = Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(Some(EmphasisMarkStyle::Dot)),
                position: Smart::Custom(OuterVAlignment::Top),
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        };
        let ov_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![ov_deco, top_dot],
            false,
        );
        let (f_ov, ov_segs) = commit_items(
            &world,
            "A",
            vec![Item::Text(shape_run(
                &world,
                0,
                "A",
                StyleChain::new(&ov_styles),
                Em::zero(),
            ))],
        );
        let ov_top = ov_segs[0].y - ov_segs[0].thickness / 2.0;
        let mut ov_marks = Vec::new();
        collect_curve_marks(&f_ov, Point::zero(), false, &mut ov_marks);
        assert_eq!(ov_marks.len(), 1);
        assert!(
            ov_marks[0].bottom_y <= ov_top - 0.11 * 12.0 + 0.02,
            "top emphasis mark bottom ({:.2}pt) must clear overline top ({ov_top:.2}pt) by 0.11em",
            ov_marks[0].bottom_y
        );
    }

    #[test]
    fn emphasis_mark_handles_cjk_latin_spacing_ligatures_and_zero_advance_combining_groups()
     {
        let world = DecoTestWorld::new();
        let dot_deco = default_emphasis_deco();
        let styles = make_styles(
            vec![FontFamily::new("MockSongti"), FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![dot_deco],
            false,
        );

        // 1) CJK-Latin spacing (`x_offset = +0.25em`, `x_advance = 1.25em`, natural `1.0em`)
        //    must center the dot under the glyph body `[0.25em, 1.25em]` -> `0.75em`.
        let mut run = shape_run(&world, 0, "中", StyleChain::new(&styles), Em::zero());
        let g = &mut run.glyphs.to_mut()[0];
        let nat = g.font.x_advance(g.glyph_id).unwrap().at(g.size).to_pt();
        g.x_offset = Em::new(0.25);
        g.x_advance += Em::new(0.25);
        let (frame, _) = commit_items(&world, "中", vec![Item::Text(run)]);
        let mut marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut marks);
        assert_eq!(marks.len(), 1);
        let expected_cx = 0.25 * 12.0 + nat / 2.0;
        assert!(
            (marks[0].center_x - expected_cx).abs() < 0.05,
            "expected centered dot at {expected_cx:.2}pt, got {:.2}pt",
            marks[0].center_x
        );

        // 2) Single ligature glyph covering 3 alphanumeric graphemes ("ffi") -> 3 evenly spaced dots.
        let mut lig_run = shape_run(&world, 0, "f", StyleChain::new(&styles), Em::zero());
        lig_run.text = "ffi";
        lig_run.glyphs.to_mut()[0].range = 0..3;
        let (lig_frame, _) = commit_items(&world, "ffi", vec![Item::Text(lig_run)]);
        let mut lig_marks = Vec::new();
        collect_curve_marks(&lig_frame, Point::zero(), false, &mut lig_marks);
        assert_eq!(
            lig_marks.len(),
            3,
            "3-letter ligature must emit 3 dots: {lig_marks:?}"
        );

        // 3) Zero-advance combining glyph split into a separate GPOS `y_offset` group
        //    must NOT emit a duplicate dot.
        let text = "e\u{0301}";
        let mut comb_run =
            shape_run(&world, 0, "e", StyleChain::new(&styles), Em::zero());
        comb_run.text = text;
        let mut base_glyph = comb_run.glyphs.all()[0].clone();
        base_glyph.range = 0..text.len();
        let mut mark_glyph = base_glyph.clone();
        mark_glyph.x_advance = Em::zero();
        mark_glyph.y_offset = Em::new(0.15);
        comb_run.glyphs = Glyphs::from_vec(vec![base_glyph, mark_glyph]);
        let (comb_frame, _) = commit_items(&world, text, vec![Item::Text(comb_run)]);
        let mut comb_marks = Vec::new();
        collect_curve_marks(&comb_frame, Point::zero(), false, &mut comb_marks);
        assert_eq!(
            comb_marks.len(),
            1,
            "zero-advance GPOS combining glyph group must not emit duplicate dot: {comb_marks:?}"
        );
    }

    #[test]
    fn emphasis_mark_ignores_omitted_evade_underline_and_overline_segments() {
        let world = DecoTestWorld::new();
        let dot_deco = default_emphasis_deco();
        let top_dot_deco = Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(Some(EmphasisMarkStyle::Dot)),
                position: Smart::Custom(OuterVAlignment::Top),
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        };

        // Narrow "I" with large negative extent leaves a segment shorter than
        // `min_width = 0.162em` under `evade: true`, so `decorate` omits the
        // line completely; emphasis marks must stay at their baseline default
        // instead of being displaced by the undrawn `offset: 24pt` / `-24pt`.
        let omitted_ul = Decoration {
            line: DecoLine::Underline {
                stroke: Stroke::default(),
                offset: Smart::Custom(Abs::pt(24.0)),
                evade: true,
                background: false,
            },
            extent: Abs::pt(-1.5),
        };
        let omitted_ov = Decoration {
            line: DecoLine::Overline {
                stroke: Stroke::default(),
                offset: Smart::Custom(Abs::pt(-24.0)),
                evade: true,
                background: false,
            },
            extent: Abs::pt(-1.5),
        };

        let plain_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![dot_deco.clone(), top_dot_deco.clone()],
            false,
        );
        let omitted_styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![omitted_ul, omitted_ov, dot_deco, top_dot_deco],
            false,
        );

        let r_plain =
            shape_run(&world, 0, "I", StyleChain::new(&plain_styles), Em::zero());
        let (f_plain, _) = commit_items(&world, "I", vec![Item::Text(r_plain)]);
        let r_omitted =
            shape_run(&world, 0, "I", StyleChain::new(&omitted_styles), Em::zero());
        let (f_omitted, _) = commit_items(&world, "I", vec![Item::Text(r_omitted)]);

        let mut omitted_lines = Vec::new();
        collect_line_segments(&f_omitted, Point::zero(), &mut omitted_lines);
        assert!(
            omitted_lines.is_empty(),
            "expected evade min-width filter to omit both lines, got {omitted_lines:?}"
        );

        let mut plain_marks = Vec::new();
        let mut omitted_marks = Vec::new();
        collect_curve_marks(&f_plain, Point::zero(), false, &mut plain_marks);
        collect_curve_marks(&f_omitted, Point::zero(), false, &mut omitted_marks);
        assert_eq!(plain_marks.len(), 2);
        assert_eq!(omitted_marks.len(), 2);
        for (p, o) in plain_marks.iter().zip(omitted_marks.iter()) {
            assert!(
                (p.top_y - o.top_y).abs() < 0.01
                    && (p.bottom_y - o.bottom_y).abs() < 0.01,
                "omitted underline/overline must not displace emphasis marks: plain={p:?}, omitted={o:?}"
            );
        }
    }

    #[test]
    fn emphasis_mark_skips_non_finite_or_out_of_range_coordinates() {
        let world = DecoTestWorld::new();
        let huge_deco = Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(Some(EmphasisMarkStyle::Dot)),
                position: Smart::Custom(OuterVAlignment::Bottom),
                offset: Smart::Custom(Abs::pt(1e40)),
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        };
        let styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![huge_deco],
            false,
        );
        let run = shape_run(&world, 0, "A", StyleChain::new(&styles), Em::zero());
        let (frame, _) = commit_items(&world, "A", vec![Item::Text(run)]);
        let mut marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut marks);
        assert!(
            marks.is_empty(),
            "out-of-range emphasis mark coordinate must be skipped safely, got {marks:?}"
        );
    }

    #[test]
    fn top_emphasis_mark_clears_tall_stacked_diacritic_glyph_bounds() {
        let world = DecoTestWorld::new();
        let top_dot = Decoration {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(Some(EmphasisMarkStyle::Dot)),
                position: Smart::Custom(OuterVAlignment::Top),
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        };
        let styles = make_styles(
            vec![FontFamily::new("Libertinus Serif")],
            12.0,
            400,
            None,
            vec![top_dot],
            false,
        );
        let run = shape_run(&world, 0, "Ẳ", StyleChain::new(&styles), Em::zero());
        let glyph = &run.glyphs.all()[0];
        let (glyph_top, _) = glyph.font.edges(
            TopEdge::Metric(TopEdgeMetric::Bounds),
            BottomEdge::Metric(BottomEdgeMetric::Bounds),
            glyph.size,
            TextEdgeBounds::Glyph(glyph.glyph_id),
        );
        let (frame, _) = commit_items(&world, "Ẳ", vec![Item::Text(run)]);
        let baseline = frame.baseline().to_pt();
        let glyph_top_y = baseline - glyph_top.to_pt();
        let mut marks = Vec::new();
        collect_curve_marks(&frame, Point::zero(), false, &mut marks);
        assert_eq!(marks.len(), 1);
        assert!(
            marks[0].bottom_y <= glyph_top_y - 0.05 * 12.0,
            "top emphasis mark bottom ({:.2}pt) must clear tall stacked diacritic 'Ẳ' top ({glyph_top_y:.2}pt)",
            marks[0].bottom_y
        );
    }
}
