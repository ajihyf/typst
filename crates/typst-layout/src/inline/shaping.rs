use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::{self, Debug, Formatter};
use std::ops::{Bound, Deref};
use std::sync::Arc;

use az::SaturatingAs;
use comemo::Tracked;
use ecow::{EcoString, EcoVec};
use rustybuzz::{BufferFlags, Feature, ShapePlan, UnicodeBuffer};
use smallvec::{SmallVec, smallvec};
use ttf_parser::Tag;
use ttf_parser::gsub::SubstitutionSubtable;
use typst_library::Feature as CompilerFeature;
use typst_library::World;
use typst_library::engine::Engine;
use typst_library::foundations::{Regex, Smart, StyleChain};
use typst_library::layout::{
    Abs, Angle, ClusterSpan, Dir, Em, Frame, FrameItem, GroupItem, Point, Rel,
    ShapedCluster, Size, TextRunMetadata, Transform,
};
use typst_library::model::{JustificationLimits, ParElem};
use typst_library::text::{
    DecoLine, FontAxis, FontFamily, FontInstance, FontStyle, FontVariant, FontVariations,
    FontWeight, Glyph, Lang, Region, ShiftSettings, StandardAxes, Tag as FontTag,
    TextEdgeBounds, TextElem, TextItem, families, features, is_default_ignorable,
    language, variant,
};
use typst_library::visualize::FixedStroke;
use typst_utils::SliceExt;
use unicode_bidi::{BidiInfo, Level as BidiLevel};
use unicode_script::{Script, UnicodeScript};

use super::{
    DrawnDecoEdge, Item, LineUnderlinePlan, Range, SpanMapper, UnderlineEntryKey,
    decorate, decorate_emphasis_marks,
};
use crate::modifiers::FrameModifyText;

const SHY: char = '\u{ad}';
const SHY_STR: &str = "\u{ad}";
const HYPHEN: char = '-';
const HYPHEN_STR: &str = "-";

/// Stroke thickness in `em` applied when synthesizing faux bold.
const SYNTHETIC_BOLD_STROKE_EM: f64 = 0.02857;
/// Horizontal skew angle in degrees applied around the baseline when
/// synthesizing faux italic (top leans right in Y-down coordinates).
const SYNTHETIC_ITALIC_SKEW_DEG: f64 = -15.0;

/// The result of shaping text.
///
/// This type contains owned or borrowed shaped text runs, which can be
/// measured, used to reshape substrings more quickly and converted into a
/// frame.
#[derive(Clone)]
pub struct ShapedText<'a> {
    /// The start of the text in the full text.
    pub base: usize,
    /// The text that was shaped.
    pub text: &'a str,
    /// The text direction.
    pub dir: Dir,
    /// The text language.
    pub lang: Lang,
    /// The text region.
    pub region: Option<Region>,
    /// The text's style properties.
    pub styles: StyleChain<'a>,
    /// The font variant.
    pub variant: FontVariant,
    /// The shaped glyphs.
    pub glyphs: Glyphs<'a>,
}

/// A copy-on-write collection of glyphs.
///
/// At the edges of the collection, there can be _trimmed_ glyphs for end-of-line
/// whitespace that should not affect layout, but should be emitted into the PDF
/// to keep things accessible.
///
/// These glyphs are not visible when deref-ing the `Glyphs` to a slice as they
/// should be ignored in almost all circumstances. They are only visible when
/// explicitly accessing [`all`](Self::all) glyphs.
#[derive(Clone)]
pub struct Glyphs<'a> {
    /// All glyphs, including the trimmed ones.
    inner: Cow<'a, [ShapedGlyph]>,
    /// The range of untrimmed glyphs.
    kept: Range,
}

impl<'a> Glyphs<'a> {
    /// Create a borrowed glyph collection from an existing slice.
    ///
    /// This happens after reshaping.
    pub fn from_slice(glyphs: &'a [ShapedGlyph]) -> Self {
        Self {
            inner: Cow::Borrowed(glyphs),
            kept: 0..glyphs.len(),
        }
    }

    /// Create an owned glyph collection from an vector.
    ///
    /// This happens after initial shaping.
    pub fn from_vec(glyphs: Vec<ShapedGlyph>) -> Self {
        let len = glyphs.len();
        Self { inner: Cow::Owned(glyphs), kept: 0..len }
    }

    /// Clone the internal glyph data to make it modifiable. Should be avoided
    /// if possible on potentially borrowed glyphs as it can be expensive
    /// (benchmarks have shown ~10% slowdown on a text-heavy document if no
    /// borrowing is used).
    pub fn to_mut(&mut self) -> &mut [ShapedGlyph] {
        &mut self.inner.to_mut()[self.kept.clone()]
    }

    /// Trims glyphs that satisfy the given condition from the start and end.
    ///
    /// Those glyphs will not be visible during normal operation anymore, only
    /// through [`all`](Self::all).
    pub fn trim(&mut self, f: impl FnMut(&ShapedGlyph) -> bool + Copy) {
        let (start, end) = self.inner.split_prefix_suffix(f);
        self.kept = start..end;
    }

    /// Accesses all glyphs, not just the untrimmed ones.
    pub fn all(&self) -> &[ShapedGlyph] {
        self.inner.as_ref()
    }

    /// Returns the index range of kept (untrimmed) glyphs within [`all`](Self::all).
    pub fn kept_range(&self) -> Range {
        self.kept.clone()
    }

    /// Whether this contains neither kept nor trimmed glyphs.
    pub fn is_fully_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

impl<'a> Deref for Glyphs<'a> {
    type Target = [ShapedGlyph];

    /// Returns only the kept (untrimmed) glyphs.
    fn deref(&self) -> &Self::Target {
        &self.inner[self.kept.clone()]
    }
}

/// A single glyph resulting from shaping.
#[derive(Debug, Clone)]
pub struct ShapedGlyph {
    /// The font the glyph is contained in.
    pub font: FontInstance,
    /// The glyph's index in the font.
    pub glyph_id: u16,
    /// The advance width of the glyph.
    pub x_advance: Em,
    /// The horizontal offset of the glyph.
    pub x_offset: Em,
    /// The vertical offset of the glyph.
    pub y_offset: Em,
    /// The font size for the glyph.
    pub size: Abs,
    /// The adjustability of the glyph.
    pub adjustability: Adjustability,
    /// The byte range of this glyph's cluster in the full inline layout. A
    /// cluster is a sequence of one or multiple glyphs that cannot be separated
    /// and must always be treated as a union.
    ///
    /// The range values of the glyphs in a [`ShapedText`] should not overlap
    /// with each other, and they should be monotonically increasing (for
    /// left-to-right or top-to-bottom text) or monotonically decreasing (for
    /// right-to-left or bottom-to-top text).
    pub range: Range,
    /// Whether splitting the shaping result before this glyph would yield the
    /// same results as shaping the parts to both sides of `text_index`
    /// separately.
    pub safe_to_break: bool,
    /// The first char in this glyph's cluster.
    pub c: char,
    /// Whether this glyph is justifiable for CJK scripts.
    pub is_justifiable: bool,
    /// The script of the glyph.
    pub script: Script,
}

#[derive(Debug, Default, Clone)]
pub struct Adjustability {
    /// The left and right stretchability
    pub stretchability: (Em, Em),
    /// The left and right shrinkability
    pub shrinkability: (Em, Em),
}

impl ShapedGlyph {
    /// Whether the glyph is a space.
    pub fn is_space(&self) -> bool {
        is_space(self.c)
    }

    /// Whether the glyph is justifiable.
    pub fn is_justifiable(&self) -> bool {
        // GB style is not relevant here.
        self.is_justifiable
    }

    /// Whether the glyph is part of Chinese or Japanese script (i.e. CJ, not CJK).
    pub fn is_cj_script(&self) -> bool {
        is_cj_script(self.c, self.script)
    }

    pub fn is_cjk_punctuation(&self) -> bool {
        self.is_cjk_left_aligned_punctuation(CjkPunctStyle::Gb)
            || self.is_cjk_right_aligned_punctuation()
            || self.is_cjk_center_aligned_punctuation(CjkPunctStyle::Gb)
    }

    /// See <https://www.w3.org/TR/clreq/#punctuation_width_adjustment>
    pub fn is_cjk_left_aligned_punctuation(&self, style: CjkPunctStyle) -> bool {
        is_cjk_left_aligned_punctuation(
            self.c,
            self.x_advance,
            self.stretchability(),
            style,
        )
    }

    /// See <https://www.w3.org/TR/clreq/#punctuation_width_adjustment>
    pub fn is_cjk_right_aligned_punctuation(&self) -> bool {
        is_cjk_right_aligned_punctuation(self.c, self.x_advance, self.stretchability())
    }

    /// See <https://www.w3.org/TR/clreq/#punctuation_width_adjustment>
    pub fn is_cjk_center_aligned_punctuation(&self, style: CjkPunctStyle) -> bool {
        is_cjk_center_aligned_punctuation(self.c, style)
    }

    /// Whether the glyph is a western letter or number.
    pub fn is_letter_or_number(&self) -> bool {
        matches!(self.c.script(), Script::Latin | Script::Greek | Script::Cyrillic)
            || matches!(self.c, '#' | '$' | '%' | '&')
            || self.c.is_ascii_digit()
    }

    /// The amount by which the glyph's advance width is allowed to be shrunk or
    /// stretched to improve justification.
    pub fn base_adjustability(
        &self,
        style: CjkPunctStyle,
        limits: &JustificationLimits,
        font_size: Abs,
        stretchable: bool,
    ) -> Adjustability {
        let width = self.x_advance;

        // Do not ever shrink away more than three quarters of the glyph. As the
        // width approaches zero, justification gets increasingly expensive and
        // if negative it may not terminate.
        let limited = |v: Em| v.min(width * 0.75);

        if self.is_space() {
            // To a space, both the spacing and tracking limits apply, just like
            // `text.tracking` and `text.spacing` both apply to spaces.
            let max = limits.spacing().max + limits.tracking().max;
            let min = limits.spacing().min + limits.tracking().min;
            Adjustability {
                stretchability: (
                    Em::zero(),
                    (max - Rel::one())
                        .map(|length| Em::from_length(length, font_size))
                        .relative_to(width)
                        .max(Em::zero()),
                ),
                shrinkability: (
                    Em::zero(),
                    limited(
                        (Rel::one() - min)
                            .map(|length| Em::from_length(length, font_size))
                            .relative_to(width),
                    ),
                ),
            }
        } else if self.is_cjk_left_aligned_punctuation(style) {
            Adjustability {
                stretchability: (Em::zero(), Em::zero()),
                shrinkability: (Em::zero(), width / 2.0),
            }
        } else if self.is_cjk_right_aligned_punctuation() {
            Adjustability {
                stretchability: (Em::zero(), Em::zero()),
                shrinkability: (width / 2.0, Em::zero()),
            }
        } else if self.is_cjk_center_aligned_punctuation(style) {
            Adjustability {
                stretchability: (Em::zero(), Em::zero()),
                shrinkability: (width / 4.0, width / 4.0),
            }
        } else if stretchable {
            Adjustability {
                stretchability: (
                    Em::zero(),
                    Em::from_length(limits.tracking().max, font_size).max(Em::zero()),
                ),
                shrinkability: (
                    Em::zero(),
                    limited(Em::from_length(-limits.tracking().min, font_size)),
                ),
            }
        } else {
            Adjustability::default()
        }
    }

    /// The stretchability of the character.
    pub fn stretchability(&self) -> (Em, Em) {
        self.adjustability.stretchability
    }

    /// The shrinkability of the character.
    pub fn shrinkability(&self) -> (Em, Em) {
        self.adjustability.shrinkability
    }

    /// Shrink the width of glyph on the left side.
    pub fn shrink_left(&mut self, amount: Em) {
        self.x_offset -= amount;
        self.x_advance -= amount;
        self.adjustability.shrinkability.0 -= amount;
    }

    /// Shrink the width of glyph on the right side.
    pub fn shrink_right(&mut self, amount: Em) {
        self.x_advance -= amount;
        self.adjustability.shrinkability.1 -= amount;
    }

    /// Compute left and right justification adjustments for a kept glyph.
    pub(super) fn justified_adjustments(
        &self,
        justification_ratio: f64,
        extra_justification: Abs,
        glyph_size: Abs,
    ) -> (Em, Em) {
        let adjustability_left = if justification_ratio < 0.0 {
            self.shrinkability().0
        } else {
            self.stretchability().0
        };
        let adjustability_right = if justification_ratio < 0.0 {
            self.shrinkability().1
        } else {
            self.stretchability().1
        };

        let justification_left = adjustability_left * justification_ratio;
        let mut justification_right = adjustability_right * justification_ratio;
        if self.is_justifiable() {
            justification_right += Em::from_abs(extra_justification, glyph_size);
        }

        (justification_left, justification_right)
    }
}

impl<'a> ShapedText<'a> {
    /// Build the shaped text's frame.
    ///
    /// The `justification` defines how much extra advance width each
    /// [justifiable glyph](ShapedGlyph::is_justifiable) will get.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        &self,
        engine: &Engine,
        full_text: &str,
        spans: &SpanMapper,
        grapheme_boundaries: &[usize],
        justification_ratio: f64,
        extra_justification: Abs,
        underline_plan: Option<&LineUnderlinePlan>,
        item_idx: usize,
        cluster_state: Option<&mut TextRunRangeState>,
    ) -> Frame {
        let (top, bottom) = self.measure(engine);
        let size = Size::new(self.width(), top + bottom);

        let mut offset = Abs::zero();
        let mut frame = Frame::soft(size);
        frame.set_baseline(top);

        let size = self.styles.resolve(TextElem::size);
        let shift = self.styles.resolve(TextElem::baseline);
        let has_script_shift = self.styles.get(TextElem::shift_settings).is_some();
        let decos = self.styles.get_cloned(TextElem::deco);
        let has_active_decos = decos.iter().any(|deco| !deco.is_emphasis_suppression());
        let fill = self.styles.get_ref(TextElem::fill);
        let stroke = self.styles.resolve(TextElem::stroke);
        let span_offset = self.styles.get(TextElem::span_offset);
        let synthesize = self.styles.get(TextElem::synthesize);
        let wants_synthetic_bold = synthesize.bold()
            && self.variant.weight >= FontWeight::SEMIBOLD
            && stroke.is_none();
        let wants_synthetic_italic = synthesize.italic()
            && matches!(self.variant.style, FontStyle::Italic | FontStyle::Oblique);
        let custom_variations = (wants_synthetic_bold || wants_synthetic_italic)
            .then(|| self.styles.get_cloned(TextElem::variations));

        let mut i = 0;
        for (group_idx, ((font, y_offset, glyph_size), group)) in self
            .glyphs
            .all()
            .group_by_key(|g| (g.font.clone(), g.y_offset, g.size))
            .enumerate()
        {
            let mut range = group[0].range.clone();
            for glyph in group {
                range.start = range.start.min(glyph.range.start);
                range.end = range.end.max(glyph.range.end);
            }

            let y_offset_abs = y_offset.at(size);
            let script_y_offset =
                if has_script_shift { y_offset_abs } else { Abs::zero() };
            let y_compensation = y_offset_abs - script_y_offset;
            let pos = Point::new(offset, top + shift - y_offset_abs);
            let glyphs: Vec<Glyph> = group
                .iter()
                .map(|shaped: &ShapedGlyph| {
                    // Whether the glyph is _not_ trimmed end-of-line
                    // whitespace. Trimmed whitespace has its advance width and
                    // offset zeroed out and is not taken into account for
                    // justification.
                    let kept = self.glyphs.kept.contains(&i);

                    let (x_advance, x_offset) = if kept {
                        let (justification_left, justification_right) = shaped
                            .justified_adjustments(
                                justification_ratio,
                                extra_justification,
                                glyph_size,
                            );

                        frame.size_mut().x += justification_left.at(glyph_size)
                            + justification_right.at(glyph_size);

                        (
                            shaped.x_advance + justification_left + justification_right,
                            shaped.x_offset + justification_left,
                        )
                    } else {
                        (Em::zero(), Em::zero())
                    };
                    i += 1;

                    // We may not be able to reach the offset completely if
                    // it exceeds u16, but better to have a roughly correct
                    // span offset than nothing.
                    let mut span = spans.span_at(shaped.range.start);
                    span.1 = span.1.saturating_add(span_offset.saturating_as());

                    // |<---- a Glyph ---->|
                    //  -->|ShapedGlyph|<--
                    // +---+-----------+---+
                    // |   |  *********|   |
                    // |   |  *        |   |
                    // |   |  *    ****|   |
                    // |   |  *       *|   |
                    // |   |  *********|   |
                    // +---+--+--------+---+
                    //   A   B     C     D
                    // Note A, B, D could be positive, zero, or negative.
                    // A: justification_left
                    // B: ShapedGlyph's x_offset
                    //    (though a small part of the glyph may go inside B)
                    // B+C: ShapedGlyph's x_advance
                    // D: justification_right
                    // A+B: Glyph's x_offset
                    // A+B+C+D: Glyph's x_advance
                    Glyph {
                        id: shaped.glyph_id,
                        x_advance,
                        x_offset,
                        y_advance: Em::zero(),
                        y_offset: Em::zero(),
                        range: (shaped.range.start - range.start).saturating_as()
                            ..(shaped.range.end - range.start).saturating_as(),
                        span,
                    }
                })
                .collect();

            let needs_fake_bold = wants_synthetic_bold
                && !has_native_bold(&font)
                && !custom_variations
                    .as_ref()
                    .is_some_and(|cv| explicitly_suppresses_bold(&font, cv));
            let needs_fake_italic = wants_synthetic_italic
                && !has_native_italic(&font)
                && !custom_variations
                    .as_ref()
                    .is_some_and(|cv| explicitly_suppresses_italic(&font, cv));

            let item_stroke = if needs_fake_bold {
                Some(FixedStroke::from_pair(
                    fill.clone(),
                    Em::new(SYNTHETIC_BOLD_STROKE_EM).at(glyph_size),
                ))
            } else {
                stroke.clone().map(|s| s.unwrap_or_default())
            };

            let item = TextItem {
                font,
                size: glyph_size,
                lang: self.lang,
                region: self.region,
                fill: fill.clone(),
                stroke: item_stroke,
                text: self.text[range.start - self.base..range.end - self.base].into(),
                glyphs,
            };

            let width = item.width();
            let wrap_text = |text_item: TextItem| {
                if needs_fake_italic {
                    let mut inner = Frame::soft(Size::zero());
                    inner.push(Point::zero(), FrameItem::Text(text_item));
                    let mut group = GroupItem::new(inner);
                    group.transform = Transform::skew(
                        Angle::deg(SYNTHETIC_ITALIC_SKEW_DEG),
                        Angle::zero(),
                    );
                    FrameItem::Group(group)
                } else {
                    FrameItem::Text(text_item)
                }
            };

            if !has_active_decos {
                frame.push(pos, wrap_text(item));
            } else {
                // Apply line decorations and emphasis marks outside any
                // synthetic italic skew group so underlines, overlines,
                // strikethroughs, highlights, and emphasis marks remain
                // unskewed.
                frame.push(pos, wrap_text(item.clone()));
                let mut drawn_underline_bottom: Option<Abs> = None;
                let mut drawn_overline_top: Option<Abs> = None;
                for (deco_idx, deco) in decos.iter().enumerate() {
                    if matches!(deco.line, DecoLine::EmphasisMark { .. }) {
                        continue;
                    }
                    let resolved_underline = underline_plan.and_then(|plan| {
                        plan.get(UnderlineEntryKey { item_idx, group_idx, deco_idx })
                    });
                    if underline_plan.is_some()
                        && matches!(deco.line, DecoLine::Underline { .. })
                        && resolved_underline.is_none()
                    {
                        continue;
                    }
                    match decorate(
                        &mut frame,
                        deco,
                        &item,
                        width,
                        shift,
                        pos,
                        resolved_underline,
                    ) {
                        Some(DrawnDecoEdge::UnderlineBottom(bottom)) => {
                            drawn_underline_bottom = Some(
                                drawn_underline_bottom
                                    .map_or(bottom, |prev| prev.max(bottom)),
                            );
                        }
                        Some(DrawnDecoEdge::OverlineTop(top)) => {
                            drawn_overline_top = Some(
                                drawn_overline_top.map_or(top, |prev| prev.min(top)),
                            );
                        }
                        None => {}
                    }
                }
                decorate_emphasis_marks(
                    &mut frame,
                    &decos,
                    &item,
                    y_compensation,
                    pos,
                    drawn_underline_bottom,
                    drawn_overline_top,
                );
            }

            offset += width;
        }

        let mut built_state = None;
        if engine.library.features.is_enabled(CompilerFeature::EditorMetadata)
            && let Some((run_meta, state)) = self.build_text_run_meta(
                full_text,
                spans,
                grapheme_boundaries,
                top,
                size,
                shift,
                span_offset,
                justification_ratio,
                extra_justification,
            )
        {
            frame.set_text_run_meta(run_meta);
            built_state = Some(state);
        }

        frame.modify_text(self.styles);
        if frame.text_run_meta().is_some()
            && let Some(state) = built_state
            && let Some(out_state) = cluster_state
        {
            *out_state = state;
        }
        frame
    }

    /// Build unsplit shaped cluster metadata for [`CompilerFeature::EditorMetadata`]
    /// directly from `self.glyphs.all()` before `(font, y_offset, size)`
    /// splitting or synthetic-italic wrapping, coalescing intra-run clusters
    /// that belong to the same UAX #29 extended grapheme cluster in `full_text`.
    #[allow(clippy::too_many_arguments)]
    fn build_text_run_meta(
        &self,
        full_text: &str,
        spans: &SpanMapper,
        grapheme_boundaries: &[usize],
        top: Abs,
        size: Abs,
        shift: Abs,
        span_offset: usize,
        justification_ratio: f64,
        extra_justification: Abs,
    ) -> Option<(TextRunMetadata, TextRunRangeState)> {
        let all = self.glyphs.all();
        if all.is_empty() {
            return None;
        }

        // Synthetic hyphens (`ShapedText::hyphen`) borrow static `SHY_STR` /
        // `HYPHEN_STR` literals rather than slicing `full_text`; check pointer
        // identity so even `full_text` containing `\u{AD}` or `-` at `self.base`
        // never mistakes a synthetic hyphen for a real slice of `full_text`.
        let is_source_slice = full_text
            .get(self.base..self.base + self.text.len())
            .is_some_and(|s| std::ptr::eq(s.as_ptr(), self.text.as_ptr()));
        let has_atomic = is_source_slice && spans.has_atomic_entries();
        let mut clusters: Vec<ShapedCluster> = Vec::with_capacity(all.len());
        let mut ranges: Vec<ClusterRangeMeta> = Vec::with_capacity(all.len());
        let mut index = ClusterIntervalIndex::default();
        let mut cursor_x = Abs::zero();
        let mut idx = 0;
        let is_ltr = self.dir.is_positive();

        while idx < all.len() {
            let first = &all[idx];
            let mut cluster_range = first.range.clone();
            let mut prev_glyph_range = first.range.clone();
            let cluster_start_x = cursor_x;
            let mut cluster_width = Abs::zero();

            // Select the base/anchor glyph for baseline and font metrics:
            // prefer largest advance, breaking ties by smallest |y_offset|,
            // then first glyph in LTR or last glyph in RTL.
            let mut anchor_adv = Abs::zero();
            let mut anchor_y_off_abs = Abs::inf();
            let mut anchor_y_off = Abs::zero();
            let mut anchor_idx = idx;
            let mut has_anchor = false;

            while idx < all.len() {
                let shaped = &all[idx];
                if has_anchor {
                    let same_hb_cluster = shaped.range == prev_glyph_range;
                    let same_atomic = if has_atomic
                        && !prev_glyph_range.is_empty()
                        && !shaped.range.is_empty()
                    {
                        let prev_probe = if is_ltr {
                            prev_glyph_range.end.saturating_sub(1)
                        } else {
                            prev_glyph_range.start
                        };
                        let cur_probe = if is_ltr {
                            shaped.range.start
                        } else {
                            shaped.range.end.saturating_sub(1)
                        };
                        let (prev_entry_idx, _, prev_is_atomic) =
                            spans.span_entry_at(prev_probe);
                        if prev_is_atomic {
                            let (cur_entry_idx, _, cur_is_atomic) =
                                spans.span_entry_at(cur_probe);
                            cur_is_atomic && cur_entry_idx == prev_entry_idx
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !same_hb_cluster && !same_atomic {
                        break;
                    }
                }

                let kept = self.glyphs.kept.contains(&idx);
                let adv_abs = if kept {
                    let (justification_left, justification_right) = shaped
                        .justified_adjustments(
                            justification_ratio,
                            extra_justification,
                            shaped.size,
                        );
                    (shaped.x_advance + justification_left + justification_right)
                        .at(shaped.size)
                } else {
                    Abs::zero()
                };
                let y_off_abs = shaped.y_offset.at(size);

                cluster_range.start = cluster_range.start.min(shaped.range.start);
                cluster_range.end = cluster_range.end.max(shaped.range.end);
                prev_glyph_range = shaped.range.clone();
                cluster_width += adv_abs;
                cursor_x += adv_abs;

                let cand_adv = adv_abs.max(Abs::zero());
                let cand_y_abs = y_off_abs.abs();
                let is_better_anchor = !has_anchor
                    || cand_adv > anchor_adv
                    || (cand_adv == anchor_adv && cand_y_abs < anchor_y_off_abs)
                    || (cand_adv == anchor_adv
                        && cand_y_abs == anchor_y_off_abs
                        && !is_ltr);
                if is_better_anchor {
                    has_anchor = true;
                    anchor_adv = cand_adv;
                    anchor_y_off_abs = cand_y_abs;
                    anchor_y_off = y_off_abs;
                    anchor_idx = idx;
                }

                idx += 1;
            }

            let anchor = &all[anchor_idx];
            let (ascent, descent) = measure_typographic_font(&anchor.font, anchor.size);
            let (clean_range, text, g_range, pieces, span, is_synthetic) =
                if is_source_slice {
                    let clean = trim_bidi_embedding_range(full_text, cluster_range);
                    let slice = full_text
                        .get(clean.clone())
                        .map_or_else(EcoString::new, EcoString::from);
                    let (pieces, atomic_bounds) =
                        spans.spans_in_with_atomic_bounds(clean.clone(), span_offset);
                    let mut g = grapheme_closed_range(
                        grapheme_boundaries,
                        full_text,
                        clean.clone(),
                    );
                    if let Some(atomic_bounds) = atomic_bounds {
                        let atomic_g = grapheme_closed_range(
                            grapheme_boundaries,
                            full_text,
                            atomic_bounds,
                        );
                        if !atomic_g.is_empty() {
                            g = if g.is_empty() {
                                atomic_g
                            } else {
                                g.start.min(atomic_g.start)..g.end.max(atomic_g.end)
                            };
                        }
                    }
                    let span = pieces.first().map_or_else(
                        || {
                            let mut fallback = spans.span_at(clean.start);
                            fallback.1 =
                                fallback.1.saturating_add(span_offset.saturating_as());
                            fallback
                        },
                        |piece| piece.span,
                    );
                    (clean, slice, g, pieces, span, false)
                } else if self.text == SHY_STR
                    && let Some(shy_start) =
                        cluster_range.start.checked_sub(SHY.len_utf8())
                    && full_text.get(shy_start..cluster_range.start) == Some(SHY_STR)
                {
                    // Explicit soft hyphen (`\u{00AD}`) materialized at a line break:
                    // attribute it to the actual `\u{00AD}` byte range immediately
                    // preceding `pos` rather than stealing the next line's first char.
                    let shy_range = shy_start..cluster_range.start;
                    let pieces = spans.spans_in(shy_range.clone(), span_offset);
                    let span = pieces.first().map_or_else(
                        || {
                            let mut fallback = spans.span_at(shy_range.start);
                            fallback.1 =
                                fallback.1.saturating_add(span_offset.saturating_as());
                            fallback
                        },
                        |piece| piece.span,
                    );
                    (shy_range, EcoString::from(SHY_STR), 0..0, pieces, span, false)
                } else {
                    // Layout-only synthetic hyphen (automatic discretionary hyphenation
                    // or repeated line-start hard hyphen): mark `is_synthetic = true`
                    // and record both sides of the break boundary (`break_pos - 1` and
                    // `break_pos`) in `spans` so consumers suppress editable text cells
                    // while unioning visual bounds only when the same Inline Atom wraps
                    // across the break.
                    let text_start = cluster_range.start.saturating_sub(self.base);
                    let text_end =
                        cluster_range.end.saturating_sub(self.base).min(self.text.len());
                    let slice = self
                        .text
                        .get(text_start..text_end)
                        .map_or_else(EcoString::new, EcoString::from);
                    let before_span = cluster_range.start.checked_sub(1).map(|p| {
                        let mut s = spans.span_at(p);
                        s.1 = s.1.saturating_add(span_offset.saturating_as());
                        s
                    });
                    let mut after_span = spans.span_at(cluster_range.start);
                    after_span.1 =
                        after_span.1.saturating_add(span_offset.saturating_as());
                    let mut pieces = EcoVec::new();
                    if let Some(before) = before_span
                        && !before.0.is_detached()
                    {
                        pieces.push(ClusterSpan {
                            range: 0..0,
                            span: before,
                            is_atomic: false,
                        });
                    }
                    if !after_span.0.is_detached() {
                        pieces.push(ClusterSpan {
                            range: 0..slice.len(),
                            span: after_span,
                            is_atomic: false,
                        });
                    }
                    let span =
                        before_span.filter(|s| !s.0.is_detached()).unwrap_or(after_span);
                    (cluster_range, slice, 0..0, pieces, span, true)
                };
            let candidate = ShapedCluster {
                span,
                spans: pieces,
                text,
                x: cluster_start_x,
                baseline: top + shift - anchor_y_off,
                width: cluster_width,
                ascent,
                descent,
                font_size: anchor.size,
                is_synthetic,
            };
            let cand_meta =
                ClusterRangeMeta { text_range: clean_range, grapheme_range: g_range };

            if !cand_meta.grapheme_range.is_empty()
                && let Some(existing_idx) =
                    index.find_overlapping(&clusters, &ranges, &candidate, &cand_meta)
            {
                let old_grapheme = ranges[existing_idx].grapheme_range.clone();
                merge_cluster_into(
                    &mut clusters[existing_idx],
                    &mut ranges[existing_idx],
                    &candidate,
                    &cand_meta,
                    Abs::zero(),
                    Abs::zero(),
                    full_text,
                );
                if ranges[existing_idx].grapheme_range != old_grapheme {
                    index.expand(&ranges[existing_idx].grapheme_range);
                }
            } else {
                let new_idx = clusters.len();
                index.insert(new_idx, &cand_meta.grapheme_range);
                clusters.push(candidate);
                ranges.push(cand_meta);
            }
        }

        (!clusters.is_empty()).then_some((
            TextRunMetadata { dir: self.dir, clusters },
            TextRunRangeState { ranges, index },
        ))
    }

    /// Computes the width of a run of glyphs relative to the font size,
    /// accounting for their individual scaling factors and other font metrics.
    pub fn width(&self) -> Abs {
        self.glyphs.iter().map(|g| g.x_advance.at(g.size)).sum()
    }

    /// Measure the top and bottom extent of this text.
    pub fn measure(&self, engine: &Engine) -> (Abs, Abs) {
        let mut top = Abs::zero();
        let mut bottom = Abs::zero();

        let size = self.styles.resolve(TextElem::size);
        let top_edge = self.styles.get(TextElem::top_edge);
        let bottom_edge = self.styles.get(TextElem::bottom_edge);

        // Expand top and bottom by reading the font's vertical metrics.
        let mut expand = |font: &FontInstance, bounds: TextEdgeBounds| {
            let (t, b) = font.edges(top_edge, bottom_edge, size, bounds);
            top.set_max(t);
            bottom.set_max(b);
        };

        if self.glyphs.is_fully_empty() {
            if let Some(font) =
                select_primary_font(engine, self.styles, self.variant, size)
            {
                expand(&font, TextEdgeBounds::Zero);
            }
        } else {
            for g in self.glyphs.iter() {
                expand(&g.font, TextEdgeBounds::Glyph(g.glyph_id));
            }
        }

        (top, bottom)
    }

    /// Measure the typographic ascender and descender extent of this text for
    /// editor line metadata.
    pub(super) fn measure_typographic(&self, engine: &Engine) -> (Abs, Abs) {
        let mut ascent = Abs::zero();
        let mut descent = Abs::zero();

        if self.glyphs.is_fully_empty() {
            let size = self.styles.resolve(TextElem::size);
            if let Some(font) =
                select_primary_font(engine, self.styles, self.variant, size)
            {
                (ascent, descent) = measure_typographic_font(&font, size);
            }
        } else {
            let iter = if self.glyphs.is_empty() {
                self.glyphs.all().iter()
            } else {
                self.glyphs.iter()
            };
            for g in iter {
                let (a, d) = measure_typographic_font(&g.font, g.size);
                ascent.set_max(a);
                descent.set_max(d);
            }
        }

        if ascent + descent <= Abs::zero() {
            let (top, bottom) = self.measure(engine);
            if top + bottom > Abs::zero() {
                (top.max(Abs::zero()), bottom.max(Abs::zero()))
            } else {
                let size = self.styles.resolve(TextElem::size);
                (size * 0.85, size * 0.25)
            }
        } else {
            (ascent, descent)
        }
    }

    /// How many glyphs are in the text where we can insert additional
    /// space when encountering underfull lines.
    pub fn justifiables(&self) -> usize {
        self.glyphs.iter().filter(|g| g.is_justifiable()).count()
    }

    /// Whether the last glyph is a CJK character which should not be justified
    /// on line end.
    pub fn cjk_justifiable_at_last(&self) -> bool {
        self.glyphs
            .last()
            .map(|g| g.is_cj_script() || g.is_cjk_punctuation())
            .unwrap_or(false)
    }

    /// The stretchability of the text.
    pub fn stretchability(&self) -> Abs {
        self.glyphs
            .iter()
            .map(|g| (g.stretchability().0 + g.stretchability().1).at(g.size))
            .sum()
    }

    /// The shrinkability of the text
    pub fn shrinkability(&self) -> Abs {
        self.glyphs
            .iter()
            .map(|g| (g.shrinkability().0 + g.shrinkability().1).at(g.size))
            .sum()
    }

    /// Reshape a range of the shaped text, reusing information from this
    /// shaping process if possible.
    ///
    /// The text `range` is relative to the whole inline layout.
    pub fn reshape(&'a self, engine: &Engine, text_range: Range) -> ShapedText<'a> {
        let text = &self.text[text_range.start - self.base..text_range.end - self.base];
        if let Some(glyphs) = self.slice_safe_to_break(text_range.clone()) {
            #[cfg(debug_assertions)]
            assert_all_glyphs_in_range(glyphs, text, text_range.clone());
            Self {
                base: text_range.start,
                text,
                dir: self.dir,
                lang: self.lang,
                region: self.region,
                styles: self.styles,
                variant: self.variant,
                glyphs: Glyphs::from_slice(glyphs),
            }
        } else {
            shape(
                engine,
                text_range.start,
                text,
                self.styles,
                self.dir,
                self.lang,
                self.region,
            )
        }
    }

    /// Derive an empty text run with the same properties as this one.
    pub fn empty(&self) -> Self {
        Self { text: "", glyphs: Glyphs::from_slice(&[]), ..*self }
    }

    /// Creates shaped text containing a hyphen.
    ///
    /// If `soft` is true, the item will map to plain text as a soft hyphen.
    /// Otherwise, it will map to a normal hyphen.
    pub fn hyphen(
        engine: &Engine,
        fallback: bool,
        base: &ShapedText<'a>,
        pos: usize,
        soft: bool,
    ) -> Option<Self> {
        let world = engine.world;
        let book = world.book();
        let fallback_func = if fallback {
            Some(|| book.select_fallback(None, base.variant, "-"))
        } else {
            None
        };
        let mut chain = families(base.styles)
            .filter(|family| family.covers().is_none_or(|c| c.is_match("-")))
            .map(|family| book.select(family.as_str(), base.variant))
            .chain(fallback_func.iter().map(|f| f()))
            .flatten();

        chain.find_map(|id| {
            let size = base.styles.resolve(TextElem::size);
            let variations = base.styles.get_cloned(TextElem::variations);
            let font = world
                .font(id)
                .map(|font| font.instantiate(base.variant, size, &variations))?;
            let ttf = font.ttf();
            let glyph_id = ttf.glyph_index('-')?;
            let x_advance = font.to_em(ttf.glyph_hor_advance(glyph_id)?);
            let (c, text) = if soft { (SHY, SHY_STR) } else { (HYPHEN, HYPHEN_STR) };

            Some(ShapedText {
                base: pos,
                text,
                dir: base.dir,
                lang: base.lang,
                region: base.region,
                styles: base.styles,
                variant: base.variant,
                glyphs: Glyphs::from_vec(vec![ShapedGlyph {
                    font,
                    glyph_id: glyph_id.0,
                    x_advance,
                    x_offset: Em::zero(),
                    y_offset: Em::zero(),
                    size,
                    adjustability: Adjustability::default(),
                    range: pos..pos + text.len(),
                    safe_to_break: true,
                    c,
                    is_justifiable: false,
                    script: Script::Common,
                }]),
            })
        })
    }

    /// Find the subslice of glyphs that represent the given text range if both
    /// sides are safe to break.
    fn slice_safe_to_break(&self, text_range: Range) -> Option<&[ShapedGlyph]> {
        let Range { mut start, mut end } = text_range;
        if !self.dir.is_positive() {
            std::mem::swap(&mut start, &mut end);
        }

        let left = self.find_safe_to_break(start)?;
        let right = self.find_safe_to_break(end)?;
        Some(&self.glyphs[left..right])
    }

    /// Find the glyph offset matching the text index that is most towards the
    /// start of the text and safe-to-break.
    fn find_safe_to_break(&self, text_index: usize) -> Option<usize> {
        let ltr = self.dir.is_positive();

        // Handle edge cases.
        let len = self.glyphs.len();
        if text_index == self.base {
            return Some(if ltr { 0 } else { len });
        } else if text_index == self.base + self.text.len() {
            return Some(if ltr { len } else { 0 });
        }

        // Find any glyph with the text index.
        let found = self.glyphs.binary_search_by(|g: &ShapedGlyph| {
            let ordering = g.range.start.cmp(&text_index);
            if ltr { ordering } else { ordering.reverse() }
        });

        let mut idx = match found {
            Ok(idx) => idx,
            Err(idx) => {
                // Handle the special case where we break before a '\n'
                //
                // For example: (assume `a` is a CJK character with three bytes)
                // text:  " a     \n b  "
                // index:   0 1 2 3  4 5
                // text_index:    ^
                // glyphs:  0     .  1
                //
                // We will get found = Err(1), because '\n' does not have a
                // glyph. But it's safe to break here. Thus the following
                // condition:
                // - glyphs[0].end == text_index == 3
                // - text[3] == '\n'
                return (idx > 0
                    && self.glyphs[idx - 1].range.end == text_index
                    && self.text[text_index - self.base..].starts_with('\n'))
                .then_some(idx);
            }
        };

        // Search for the start-most glyph with the text index. This means
        // we take empty range glyphs at the start and leave those at the end
        // for the next line.
        let dec = if ltr { usize::checked_sub } else { usize::checked_add };
        while let Some(next) = dec(idx, 1) {
            if self.glyphs.get(next).is_none_or(|g| g.range.start != text_index) {
                break;
            }
            idx = next;
        }

        // RTL needs offset one because the left side of the range should be
        // exclusive and the right side inclusive, contrary to the normal
        // behaviour of ranges.
        self.glyphs[idx].safe_to_break.then_some(idx + usize::from(!ltr))
    }
}

impl Debug for ShapedText<'_> {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.text.fmt(f)
    }
}

/// Byte ranges in the paragraph's collected `full_text` tracked alongside each
/// [`ShapedCluster`] during line commitment so intra-run and cross-run UAX #29
/// extended grapheme clusters can be coalesced deterministically.
#[derive(Debug, Clone)]
pub(super) struct ClusterRangeMeta {
    pub text_range: Range,
    pub grapheme_range: Range,
}

/// Disjoint connected-component interval index over
/// [`ClusterRangeMeta::grapheme_range`] for O(log n) intra-run and cross-run
/// cluster overlap queries.
///
/// Invariant: every bucket `(start, (end, indices))` satisfies `start < end`,
/// all buckets are strictly pairwise disjoint (`b1.end <= b2.start`), and every
/// indexed cluster belongs to the unique bucket covering its `grapheme_range`.
#[derive(Debug, Default)]
pub(super) struct ClusterIntervalIndex {
    min_start: usize,
    max_end: usize,
    buckets: BTreeMap<usize, (usize, SmallVec<[usize; 2]>)>,
}

/// Range metadata and interval index tracked per committed `Item::Text` frame
/// while `Feature::EditorMetadata` is enabled.
#[derive(Debug, Default)]
pub(super) struct TextRunRangeState {
    pub ranges: Vec<ClusterRangeMeta>,
    pub index: ClusterIntervalIndex,
}

impl ClusterIntervalIndex {
    pub(super) fn overlaps_bounds(&self, other: &Self) -> bool {
        !self.buckets.is_empty()
            && !other.buckets.is_empty()
            && self.min_start < other.max_end
            && other.min_start < self.max_end
    }

    fn overlaps_range(&self, range: &Range) -> bool {
        !self.buckets.is_empty()
            && !range.is_empty()
            && self.min_start < range.end
            && range.start < self.max_end
    }

    pub(super) fn insert(&mut self, cluster_idx: usize, grapheme_range: &Range) {
        if grapheme_range.is_empty() {
            return;
        }
        if self.buckets.is_empty() {
            self.min_start = grapheme_range.start;
            self.max_end = grapheme_range.end;
            self.buckets.insert(
                grapheme_range.start,
                (grapheme_range.end, smallvec![cluster_idx]),
            );
            return;
        }
        if grapheme_range.start >= self.max_end {
            self.max_end = grapheme_range.end;
            self.buckets.insert(
                grapheme_range.start,
                (grapheme_range.end, smallvec![cluster_idx]),
            );
            return;
        }
        if grapheme_range.end <= self.min_start {
            self.min_start = grapheme_range.start;
            self.buckets.insert(
                grapheme_range.start,
                (grapheme_range.end, smallvec![cluster_idx]),
            );
            return;
        }

        self.merge_overlapping_buckets(grapheme_range, Some(cluster_idx));
    }

    pub(super) fn expand(&mut self, grapheme_range: &Range) {
        if grapheme_range.is_empty() || self.buckets.is_empty() {
            return;
        }
        self.merge_overlapping_buckets(grapheme_range, None);
    }

    fn merge_overlapping_buckets(
        &mut self,
        grapheme_range: &Range,
        new_cluster_idx: Option<usize>,
    ) {
        let mut overlapping_keys: SmallVec<[usize; 4]> = SmallVec::new();
        if let Some((&prev_start, &(prev_end, _))) =
            self.buckets.range(..=grapheme_range.start).next_back()
            && prev_end > grapheme_range.start
        {
            overlapping_keys.push(prev_start);
        }
        for (&key, _) in self.buckets.range((
            Bound::Excluded(grapheme_range.start),
            Bound::Excluded(grapheme_range.end),
        )) {
            overlapping_keys.push(key);
        }

        if new_cluster_idx.is_none()
            && overlapping_keys.len() == 1
            && let Some(&(b_end, _)) = self.buckets.get(&overlapping_keys[0])
            && overlapping_keys[0] <= grapheme_range.start
            && b_end >= grapheme_range.end
        {
            return;
        }

        let mut merged_start = grapheme_range.start;
        let mut merged_end = grapheme_range.end;
        let mut merged_indices: SmallVec<[usize; 2]> = SmallVec::new();
        for key in overlapping_keys {
            if let Some((b_end, b_indices)) = self.buckets.remove(&key) {
                merged_start = merged_start.min(key);
                merged_end = merged_end.max(b_end);
                merged_indices.extend(b_indices);
            }
        }
        if let Some(cluster_idx) = new_cluster_idx {
            merged_indices.push(cluster_idx);
        }
        self.min_start = self.min_start.min(merged_start);
        self.max_end = self.max_end.max(merged_end);
        self.buckets.insert(merged_start, (merged_end, merged_indices));
    }

    pub(super) fn find_overlapping(
        &self,
        clusters: &[ShapedCluster],
        ranges: &[ClusterRangeMeta],
        candidate: &ShapedCluster,
        cand_meta: &ClusterRangeMeta,
    ) -> Option<usize> {
        if !self.overlaps_range(&cand_meta.grapheme_range) {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut check_bucket = |indices: &[usize]| {
            for &i in indices {
                let meta = &ranges[i];
                let same_text_bytes = meta.text_range.start < cand_meta.text_range.end
                    && cand_meta.text_range.start < meta.text_range.end;
                let overlaps_grapheme = !meta.grapheme_range.is_empty()
                    && meta.grapheme_range.start < cand_meta.grapheme_range.end
                    && cand_meta.grapheme_range.start < meta.grapheme_range.end;
                let can_merge = same_text_bytes
                    || (overlaps_grapheme
                        && !shares_span_position(&clusters[i].spans, &candidate.spans));
                if can_merge {
                    best = Some(best.map_or(i, |prev| prev.max(i)));
                }
            }
        };

        if let Some((_, (prev_end, indices))) =
            self.buckets.range(..=cand_meta.grapheme_range.start).next_back()
            && *prev_end > cand_meta.grapheme_range.start
        {
            check_bucket(indices);
        }
        for (_, (_, indices)) in self.buckets.range((
            Bound::Excluded(cand_meta.grapheme_range.start),
            Bound::Excluded(cand_meta.grapheme_range.end),
        )) {
            check_bucket(indices);
        }
        best
    }
}

fn is_bidi_embedding_char(c: char) -> bool {
    matches!(c, '\u{202A}' | '\u{202B}' | '\u{202C}')
}

fn trim_bidi_embedding_range(full_text: &str, range: Range) -> Range {
    let Some(slice) = full_text.get(range.clone()) else {
        return range;
    };
    let mut start = range.start;
    let mut end = range.end;
    for ch in slice.chars() {
        if is_bidi_embedding_char(ch) {
            start += ch.len_utf8();
        } else {
            break;
        }
    }
    if start >= end {
        return range;
    }
    if let Some(tail) = full_text.get(start..end) {
        for ch in tail.chars().rev() {
            if is_bidi_embedding_char(ch) {
                end -= ch.len_utf8();
            } else {
                break;
            }
        }
    }
    if start < end { start..end } else { range }
}

fn grapheme_closed_range(boundaries: &[usize], full_text: &str, range: Range) -> Range {
    if range.is_empty() || range.end > full_text.len() || boundaries.len() < 2 {
        return 0..0;
    }
    let start_idx = boundaries.partition_point(|&b| b <= range.start).saturating_sub(1);
    let start = boundaries[start_idx];
    let end_idx = boundaries.partition_point(|&b| b < range.end);
    let end = boundaries.get(end_idx).copied().unwrap_or(full_text.len());
    start..end
}

fn shares_span_position(a: &[ClusterSpan], b: &[ClusterSpan]) -> bool {
    a.iter().any(|pa| b.iter().any(|pb| pa.span == pb.span))
}

pub(super) fn merge_cluster_into(
    target: &mut ShapedCluster,
    target_meta: &mut ClusterRangeMeta,
    src: &ShapedCluster,
    src_meta: &ClusterRangeMeta,
    x_delta: Abs,
    y_delta: Abs,
    full_text: &str,
) {
    let src_x = src.x + x_delta;
    let src_baseline = src.baseline + y_delta;

    if src.width > Abs::zero() {
        if target.width > Abs::zero() {
            let target_right = target.x + target.width;
            let src_right = src_x + src.width;
            // Only union visual bounds when the merged fragments touch or
            // overlap; visually discontiguous BiDi fragments of a custom smart
            // quote (separated by intervening characters from other tokens)
            // still coalesce logically into one cell without inflating the
            // highlight rectangle across unrelated neighbors.
            let tol = Abs::pt(0.25);
            if src_x <= target_right + tol && target.x <= src_right + tol {
                let left = target.x.min(src_x);
                let right = target_right.max(src_right);
                if src.width > target.width {
                    target.baseline = src_baseline;
                    target.ascent = src.ascent;
                    target.descent = src.descent;
                    target.font_size = src.font_size;
                }
                target.x = left;
                target.width = right - left;
            }
        } else {
            target.x = src_x;
            target.width = src.width;
            target.baseline = src_baseline;
            target.ascent = src.ascent;
            target.descent = src.descent;
            target.font_size = src.font_size;
        }
    }

    let new_start = target_meta.text_range.start.min(src_meta.text_range.start);
    let new_end = target_meta.text_range.end.max(src_meta.text_range.end);
    let target_shift = target_meta.text_range.start - new_start;
    let src_shift = src_meta.text_range.start - new_start;

    let mut merged_spans: Vec<ClusterSpan> =
        Vec::with_capacity(target.spans.len() + src.spans.len());
    for piece in target.spans.iter() {
        merged_spans.push(ClusterSpan {
            range: (piece.range.start + target_shift)..(piece.range.end + target_shift),
            span: piece.span,
            is_atomic: piece.is_atomic,
        });
    }
    for piece in src.spans.iter() {
        merged_spans.push(ClusterSpan {
            range: (piece.range.start + src_shift)..(piece.range.end + src_shift),
            span: piece.span,
            is_atomic: piece.is_atomic,
        });
    }
    merged_spans.sort_by_key(|p| (p.range.start, p.range.end));
    merged_spans.dedup();

    let mut coalesced: EcoVec<ClusterSpan> = EcoVec::with_capacity(merged_spans.len());
    for piece in merged_spans {
        if let Some(prev) = coalesced.make_mut().last_mut() {
            let contiguous_same_span = prev.is_atomic == piece.is_atomic
                && prev.span.0 == piece.span.0
                && prev.range.end == piece.range.start
                && usize::from(prev.span.1) + (prev.range.end - prev.range.start)
                    == usize::from(piece.span.1);
            if contiguous_same_span {
                prev.range.end = piece.range.end;
                continue;
            }
        }
        coalesced.push(piece);
    }

    target.spans = coalesced;
    target_meta.text_range = new_start..new_end;
    target_meta.grapheme_range =
        target_meta.grapheme_range.start.min(src_meta.grapheme_range.start)
            ..target_meta.grapheme_range.end.max(src_meta.grapheme_range.end);
    target.text = full_text
        .get(new_start..new_end)
        .map_or_else(EcoString::new, EcoString::from);
    if let Some(first_piece) = target.spans.first() {
        target.span = first_piece.span;
    }
}

/// Selects the primary font for an empty text run or linebreak anchor,
/// preferring the first available explicit font without a restricted `covers`
/// range (such as `latin-in-cjk`), then the first available explicit font,
/// before falling back to built-in fallback families.
pub(super) fn select_primary_font(
    engine: &Engine,
    styles: StyleChain,
    font_variant: FontVariant,
    size: Abs,
) -> Option<FontInstance> {
    let world = engine.world;
    let book = world.book();
    let variations = styles.get_cloned(TextElem::variations);
    let select = |family: &FontFamily| {
        book.select(family.as_str(), font_variant)
            .and_then(|id| world.font(id))
            .map(|font| font.instantiate(font_variant, size, &variations))
    };
    let explicit = styles.get_ref(TextElem::font);
    explicit
        .into_iter()
        .filter(|family| family.covers().is_none())
        .find_map(&select)
        .or_else(|| {
            explicit
                .into_iter()
                .filter(|family| family.covers().is_some())
                .find_map(&select)
        })
        .or_else(|| families(styles).skip(explicit.0.len()).find_map(&select))
}

/// Returns non-negative typographic `(ascender, -descender)` for a font at `size`.
pub(super) fn measure_typographic_font(font: &FontInstance, size: Abs) -> (Abs, Abs) {
    let metrics = font.metrics();
    let ascent = metrics.ascender.at(size).max(Abs::zero());
    let descent = (-metrics.descender).at(size).max(Abs::zero());
    (ascent, descent)
}

/// Resolves `(font_size, typographic_ascent, typographic_descent)` for a style
/// chain (used for empty lines and `LinebreakElem` anchors).
pub(super) fn measure_style_typographic(
    engine: &Engine,
    styles: StyleChain,
) -> (Abs, Abs, Abs) {
    let size = styles.resolve(TextElem::size);
    let var = variant(styles);
    if let Some(font) = select_primary_font(engine, styles, var, size) {
        let (ascent, descent) = measure_typographic_font(&font, size);
        if ascent + descent > Abs::zero() {
            return (size, ascent, descent);
        }
        let (top, bottom) = font.edges(
            styles.get(TextElem::top_edge),
            styles.get(TextElem::bottom_edge),
            size,
            TextEdgeBounds::Zero,
        );
        if top + bottom > Abs::zero() {
            return (size, top.max(Abs::zero()), bottom.max(Abs::zero()));
        }
    }
    (size, size * 0.85, size * 0.25)
}

/// Group a range of text by BiDi level and script, shape the runs and generate
/// items for them.
pub fn shape_range<'a>(
    items: &mut Vec<(Range, Item<'a>)>,
    engine: &Engine,
    text: &'a str,
    bidi: &BidiInfo<'a>,
    range: Range,
    styles: StyleChain<'a>,
) {
    let script = styles.get(TextElem::script);
    let lang = styles.get(TextElem::lang);
    let region = styles.get(TextElem::region);
    let mut process = |range: Range, level: BidiLevel| {
        let dir = if level.is_ltr() { Dir::LTR } else { Dir::RTL };
        let shaped =
            shape(engine, range.start, &text[range.clone()], styles, dir, lang, region);
        items.push((range, Item::Text(shaped)));
    };

    let mut prev_level = BidiLevel::ltr();
    let mut prev_script = Script::Unknown;
    let mut cursor = range.start;

    // Group by embedding level and script.  If the text's script is explicitly
    // set (rather than inferred from the glyphs), we keep the script at an
    // unchanging `Script::Unknown` so that only level changes cause breaks.
    for i in range.clone() {
        if !text.is_char_boundary(i) {
            continue;
        }

        let level = bidi.levels[i];
        let curr_script = match script {
            Smart::Auto => {
                text[i..].chars().next().map_or(Script::Unknown, |c| c.script())
            }
            Smart::Custom(_) => Script::Unknown,
        };

        if level != prev_level || !is_compatible(curr_script, prev_script) {
            if cursor < i {
                process(cursor..i, prev_level);
            }
            cursor = i;
            prev_level = level;
            prev_script = curr_script;
        } else if is_generic_script(prev_script) {
            prev_script = curr_script;
        }
    }

    process(cursor..range.end, prev_level);
}

/// Whether this is not a specific script.
fn is_generic_script(script: Script) -> bool {
    matches!(script, Script::Unknown | Script::Common | Script::Inherited)
}

/// Whether these script can be part of the same shape run.
fn is_compatible(a: Script, b: Script) -> bool {
    is_generic_script(a) || is_generic_script(b) || a == b
}

/// Shape text into [`ShapedText`].
#[allow(clippy::too_many_arguments)]
fn shape<'a>(
    engine: &Engine,
    base: usize,
    text: &'a str,
    styles: StyleChain<'a>,
    dir: Dir,
    lang: Lang,
    region: Option<Region>,
) -> ShapedText<'a> {
    let size = styles.resolve(TextElem::size);
    let shift_settings = styles.get(TextElem::shift_settings);
    let mut ctx = ShapingContext {
        world: engine.world,
        size,
        glyphs: vec![],
        used: vec![],
        styles,
        variant: variant(styles),
        features: features(styles),
        variations: styles.get_cloned(TextElem::variations),
        fallback: styles.get(TextElem::fallback),
        dir,
        shift_settings,
    };

    if !text.is_empty() {
        shape_segment(&mut ctx, base, text, families(styles));
    }

    track_and_space(&mut ctx);
    calculate_adjustability(&mut ctx, lang, region);

    #[cfg(debug_assertions)]
    assert_all_glyphs_in_range(&ctx.glyphs, text, base..(base + text.len()));
    #[cfg(debug_assertions)]
    assert_glyph_ranges_in_order(&ctx.glyphs, dir);

    ShapedText {
        base,
        text,
        dir,
        lang,
        region,
        styles,
        variant: ctx.variant,
        glyphs: Glyphs::from_vec(ctx.glyphs),
    }
}

/// Holds shaping results and metadata common to all shaped segments.
struct ShapingContext<'a> {
    world: Tracked<'a, dyn World + 'a>,
    glyphs: Vec<ShapedGlyph>,
    used: Vec<FontInstance>,
    styles: StyleChain<'a>,
    size: Abs,
    variant: FontVariant,
    features: Vec<rustybuzz::Feature>,
    variations: FontVariations,
    fallback: bool,
    dir: Dir,
    shift_settings: Option<ShiftSettings>,
}

pub trait SharedShapingContext<'a> {
    fn world(&self) -> Tracked<'a, dyn World + 'a>;

    /// Font families that have been used with unlimited coverage.
    ///
    /// These font families are considered exhausted and will not be used again,
    /// even if they are declared again (e.g., during fallback after normal selection).
    fn used(&mut self) -> &mut Vec<FontInstance>;

    fn first(&self) -> Option<&FontInstance>;

    fn variant(&self) -> FontVariant;

    fn fallback(&self) -> bool;

    /// The text size (for optical size axis in variable fonts).
    fn size(&self) -> Abs;

    /// Custom font variations from the style chain.
    fn variations(&self) -> &FontVariations;
}

impl<'a> SharedShapingContext<'a> for ShapingContext<'a> {
    fn world(&self) -> Tracked<'a, dyn World + 'a> {
        self.world
    }

    fn used(&mut self) -> &mut Vec<FontInstance> {
        &mut self.used
    }

    fn first(&self) -> Option<&FontInstance> {
        self.used.first()
    }

    fn variant(&self) -> FontVariant {
        self.variant
    }

    fn fallback(&self) -> bool {
        self.fallback
    }

    fn size(&self) -> Abs {
        self.size
    }

    fn variations(&self) -> &FontVariations {
        &self.variations
    }
}

pub fn get_font_and_covers<'a, C, F>(
    ctx: &mut C,
    text: &str,
    mut families: impl Iterator<Item = &'a FontFamily>,
    mut shape_tofus: F,
) -> Option<(FontInstance, Option<&'a Regex>)>
where
    C: SharedShapingContext<'a>,
    F: FnMut(&mut C, &str, FontInstance),
{
    // Find the next available family.
    let world = ctx.world();
    let book = world.book();
    let mut selection = None;
    let mut covers = None;
    for family in families.by_ref() {
        selection = book
            .select(family.as_str(), ctx.variant())
            .and_then(|id| world.font(id))
            .map(|font| font.instantiate(ctx.variant(), ctx.size(), ctx.variations()))
            .filter(|font| !ctx.used().contains(font));
        if selection.is_some() {
            covers = family.covers();
            break;
        }
    }

    // Do font fallback if the families are exhausted and fallback is enabled.
    if selection.is_none() && ctx.fallback() {
        let first = ctx.first().map(|font| font.info());
        selection = book
            .select_fallback(first, ctx.variant(), text)
            .and_then(|id| world.font(id))
            .map(|font| font.instantiate(ctx.variant(), ctx.size(), ctx.variations()))
            .filter(|font| !ctx.used().contains(font));
    }

    // Extract the font id or shape notdef glyphs if we couldn't find any font.
    let Some(font) = selection else {
        if let Some(font) = ctx.used().first().cloned() {
            shape_tofus(ctx, text, font);
        }
        return None;
    };

    // This font has been exhausted and will not be used again.
    if covers.is_none() {
        ctx.used().push(font.clone());
    }

    Some((font, covers))
}

/// Shape text with font fallback using the `families` iterator.
fn shape_segment<'a>(
    ctx: &mut ShapingContext<'a>,
    base: usize,
    text: &str,
    mut families: impl Iterator<Item = &'a FontFamily> + Clone,
) {
    // Don't try shaping newlines, tabs, or default ignorables.
    if text
        .chars()
        .all(|c| c == '\n' || c == '\t' || is_default_ignorable(c))
    {
        return;
    }

    let Some((font, covers)) =
        get_font_and_covers(ctx, text, families.by_ref(), |ctx, text, font| {
            shape_tofus(ctx, base, text, &font);
        })
    else {
        return;
    };

    // Fill the buffer with our text.
    let mut buffer = UnicodeBuffer::new();
    buffer.push_str(text);
    buffer.set_language(language(ctx.styles));
    if let Some(script) = ctx.styles.get(TextElem::script).custom().and_then(|script| {
        rustybuzz::Script::from_iso15924_tag(Tag::from_bytes(script.as_bytes()))
    }) {
        buffer.set_script(script)
    }
    buffer.set_direction(match ctx.dir {
        Dir::LTR => rustybuzz::Direction::LeftToRight,
        Dir::RTL => rustybuzz::Direction::RightToLeft,
        _ => unimplemented!("vertical text layout"),
    });
    buffer.guess_segment_properties();

    // By default, Harfbuzz will create zero-width space glyphs for default
    // ignorables. This is probably useful for GUI apps that want noticeable
    // effects on the cursor for those, but for us it's not useful and hurts
    // text extraction.
    buffer.set_flags(BufferFlags::REMOVE_DEFAULT_IGNORABLES);

    let (script_shift, script_compensation, scale, shift_feature) = ctx
        .shift_settings
        .map_or((Em::zero(), Em::zero(), Em::one(), None), |settings| {
            determine_shift(text, &font, settings)
        });

    let has_shift_feature = shift_feature.is_some();
    if let Some(feat) = shift_feature {
        // Temporarily push the feature.
        ctx.features.push(feat)
    }

    // Prepare the shape plan. This plan depends on direction, script, language,
    // and features, but is independent from the text and can thus be memoized.
    let plan = create_shape_plan(
        &font,
        buffer.direction(),
        buffer.script(),
        buffer.language().as_ref(),
        &ctx.features,
    );

    if has_shift_feature {
        ctx.features.pop();
    }

    // Shape!
    let buffer = rustybuzz::shape_with_plan(font.rusty(), &plan, buffer);
    let infos = buffer.glyph_infos();
    let pos = buffer.glyph_positions();
    let ltr = ctx.dir.is_positive();

    // Whether the character at the given offset is covered by the coverage.
    let is_covered = |offset| {
        let end = text[offset..]
            .char_indices()
            .nth(1)
            .map(|(i, _)| offset + i)
            .unwrap_or(text.len());
        covers.is_none_or(|cov| cov.is_match(&text[offset..end]))
    };

    // Collect the shaped glyphs, doing fallback and shaping parts again with
    // the next font if necessary.
    let mut i = 0;
    while i < infos.len() {
        let info = &infos[i];
        let cluster = info.cluster as usize;

        // Add the glyph to the shaped output.
        if info.glyph_id != 0 && is_covered(cluster) {
            // Assume we have the following sequence of (glyph_id, cluster):
            // [(120, 0), (80, 0), (3, 3), (755, 4), (69, 4), (424, 13),
            //  (63, 13), (193, 25), (80, 25), (3, 31)
            //
            // We then want the sequence of (glyph_id, text_range) to look as follows:
            // [(120, 0..3), (80, 0..3), (3, 3..4), (755, 4..13), (69, 4..13),
            //  (424, 13..25), (63, 13..25), (193, 25..31), (80, 25..31), (3, 31..x)]
            //
            // Each glyph in the same cluster should be assigned the full text
            // range. This is necessary because only this way krilla can
            // properly assign `ActualText` attributes in complex shaping
            // scenarios.

            // The start of the glyph's text range.
            let start = base + cluster;

            // Determine the end of the glyph's text range.
            let mut k = i;
            let step: isize = if ltr { 1 } else { -1 };
            let end = loop {
                // If we've reached the end of the glyphs, the `end` of the
                // range should be the end of the full text.
                let Some((next, next_info)) = k
                    .checked_add_signed(step)
                    .and_then(|n| infos.get(n).map(|info| (n, info)))
                else {
                    break base + text.len();
                };

                // If the cluster doesn't match anymore, we've reached the end.
                if next_info.cluster != info.cluster {
                    break base + next_info.cluster as usize;
                }

                k = next;
            };

            let c = text[cluster..].chars().next().unwrap();
            let script = c.script();
            let x_advance = font.to_em(pos[i].x_advance);
            ctx.glyphs.push(ShapedGlyph {
                font: font.clone(),
                glyph_id: info.glyph_id as u16,
                // TODO: Don't ignore y_advance.
                x_advance,
                x_offset: font.to_em(pos[i].x_offset) + script_compensation,
                y_offset: font.to_em(pos[i].y_offset) + script_shift,
                size: scale.at(ctx.size),
                adjustability: Adjustability::default(),
                range: start..end,
                safe_to_break: !info.unsafe_to_break(),
                c,
                is_justifiable: is_justifiable(
                    c,
                    script,
                    x_advance,
                    Adjustability::default().stretchability,
                ),
                script,
            });
        } else {
            // First, search for the end of the tofu sequence.
            let k = i;
            while infos.get(i + 1).is_some_and(|info| {
                info.glyph_id == 0 || !is_covered(info.cluster as usize)
            }) {
                i += 1;
            }

            // Then, determine the start and end text index for the tofu
            // sequence.
            //
            // Examples:
            // Everything is shown in visual order. Tofus are written as "_".
            // We want to find out that the tofus span the text `2..6`.
            // Note that the clusters are longer than 1 char.
            //
            // Left-to-right:
            // Text:     h a l i h a l l o
            // Glyphs:   A   _   _   C   E
            // Clusters: 0   2   4   6   8
            //              k=1 i=2
            //
            // Right-to-left:
            // Text:     O L L A H I L A H
            // Glyphs:   E   C   _   _   A
            // Clusters: 8   6   4   2   0
            //                  k=2 i=3
            let start = infos[if ltr { k } else { i }].cluster as usize;
            let end = if ltr { i.checked_add(1) } else { k.checked_sub(1) }
                .and_then(|last| infos.get(last))
                .map_or(text.len(), |info| info.cluster as usize);

            // Trim half-baked cluster.
            let remove = base + start..base + end;
            while ctx.glyphs.last().is_some_and(|g| remove.contains(&g.range.start)) {
                ctx.glyphs.pop();
            }

            // Recursively shape the tofu sequence with the next family.
            shape_segment(ctx, base + start, &text[start..end], families.clone());
        }

        i += 1;
    }

    ctx.used.pop();
}

/// Returns a `(script_shift, script_compensation, scale, feature)` quadruplet
/// describing how to produce scripts.
///
/// Those values determine how the rendered text should be transformed to
/// display sub-/super-scripts. If the OpenType feature can be used, the
/// rendered text should not be transformed in any way, and so those values are
/// neutral (`(0, 0, 1, None)`). If scripts should be synthesized, those values
/// determine how to transform the rendered text to display scripts as expected.
fn determine_shift(
    text: &str,
    font: &FontInstance,
    settings: ShiftSettings,
) -> (Em, Em, Em, Option<Feature>) {
    settings
        .typographic
        .then(|| {
            // If typographic scripts are enabled (i.e., we want to use the
            // OpenType feature instead of synthesizing if possible), we add
            // "subs"/"sups" to the feature list if supported by the font.
            // In case of a problem, we just early exit
            let gsub = font.rusty().tables().gsub?;
            let lookups = gsub.features.find(settings.kind.feature())?.lookup_indices;
            text.chars()
                .all(|c| {
                    let Some(i) = font.rusty().glyph_index(c) else { return false };
                    lookups
                        .into_iter()
                        .flat_map(|i| gsub.lookups.get(i))
                        .flat_map(|lookup| {
                            lookup.subtables.into_iter::<SubstitutionSubtable>()
                        })
                        .any(|subtable| subtable.coverage().contains(i))
                })
                .then(|| {
                    // If we can use the OpenType feature, we can keep the text
                    // as is.
                    (
                        Em::zero(),
                        Em::zero(),
                        Em::one(),
                        Some(Feature::new(settings.kind.feature(), 1, ..)),
                    )
                })
        })
        // Reunite the cases where `typographic` is `false` or where using the
        // OpenType feature would not work.
        .flatten()
        .unwrap_or_else(|| {
            let script_metrics = settings.kind.read_metrics(font.metrics());
            (
                settings.shift.unwrap_or(script_metrics.vertical_offset),
                script_metrics.horizontal_offset,
                settings.size.unwrap_or(script_metrics.height),
                None,
            )
        })
}

/// Create a shape plan.
#[comemo::memoize]
pub fn create_shape_plan(
    font: &FontInstance,
    direction: rustybuzz::Direction,
    script: rustybuzz::Script,
    language: Option<&rustybuzz::Language>,
    features: &[rustybuzz::Feature],
) -> Arc<ShapePlan> {
    Arc::new(rustybuzz::ShapePlan::new(
        font.rusty(),
        direction,
        Some(script),
        language,
        features,
    ))
}

/// Shape the text with tofus from the given font.
fn shape_tofus(ctx: &mut ShapingContext, base: usize, text: &str, font: &FontInstance) {
    let x_advance = font.x_advance(0).unwrap_or_default();
    let add_glyph = |(cluster, c): (usize, char)| {
        let start = base + cluster;
        let end = start + c.len_utf8();
        let script = c.script();
        ctx.glyphs.push(ShapedGlyph {
            font: font.clone(),
            glyph_id: 0,
            x_advance,
            x_offset: Em::zero(),
            y_offset: Em::zero(),
            size: ctx.size,
            adjustability: Adjustability::default(),
            range: start..end,
            safe_to_break: true,
            c,
            is_justifiable: is_justifiable(
                c,
                script,
                x_advance,
                Adjustability::default().stretchability,
            ),
            script,
        });
    };
    if ctx.dir.is_positive() {
        text.char_indices().for_each(add_glyph);
    } else {
        text.char_indices().rev().for_each(add_glyph);
    }
}

/// Apply tracking and spacing to the shaped glyphs.
fn track_and_space(ctx: &mut ShapingContext) {
    let tracking = Em::from_abs(ctx.styles.resolve(TextElem::tracking), ctx.size);
    let spacing = ctx
        .styles
        .resolve(TextElem::spacing)
        .map(|abs| Em::from_abs(abs, ctx.size));

    let mut glyphs = ctx.glyphs.iter_mut().peekable();
    while let Some(glyph) = glyphs.next() {
        // Make non-breaking space same width as normal space.
        if glyph.c == '\u{00A0}' {
            glyph.x_advance -= nbsp_delta(&glyph.font).unwrap_or_default();
        }

        if glyph.is_space() {
            glyph.x_advance = spacing.relative_to(glyph.x_advance);
        }

        if glyphs
            .peek()
            .is_some_and(|next| glyph.range.start != next.range.start)
        {
            glyph.x_advance += tracking;
        }
    }
}

/// Calculate stretchability and shrinkability of each glyph,
/// and CJK punctuation adjustments according to Chinese Layout Requirements.
fn calculate_adjustability(ctx: &mut ShapingContext, lang: Lang, region: Option<Region>) {
    let style = cjk_punct_style(lang, region);
    let limits = ctx.styles.get(ParElem::justification_limits);
    let font_size = ctx.size;

    let mut glyphs = ctx.glyphs.iter_mut().peekable();
    while let Some(glyph) = glyphs.next() {
        // Do not apply adjustability to a glyph if there is another one in the
        // same cluster.
        let stretchable =
            glyphs.peek().is_none_or(|next| glyph.range.start != next.range.start);

        glyph.adjustability =
            glyph.base_adjustability(style, &limits, font_size, stretchable);
    }

    let mut glyphs = ctx.glyphs.iter_mut().peekable();
    while let Some(glyph) = glyphs.next() {
        // CNS style needs not further adjustment.
        if glyph.is_cjk_punctuation() && matches!(style, CjkPunctStyle::Cns) {
            continue;
        }

        // Now we apply consecutive punctuation adjustment, specified in Chinese Layout.
        // Requirements, section 3.1.6.1 Punctuation Adjustment Space, and Japanese Layout
        // Requirements, section 3.1 Line Composition Rules for Punctuation Marks
        let Some(next) = glyphs.peek_mut() else { continue };
        let width = glyph.x_advance;
        let delta = width / 2.0;
        if glyph.is_cjk_punctuation()
            && next.is_cjk_punctuation()
            && (glyph.shrinkability().1 + next.shrinkability().0) >= delta
        {
            let left_delta = glyph.shrinkability().1.min(delta);
            glyph.shrink_right(left_delta);
            next.shrink_left(delta - left_delta);
        }
    }
}

/// Returns the last explicit custom variation value for `tag`, matching
/// [`FontVariations::normalized`] precedence where later entries win.
fn custom_variation_value(custom: &FontVariations, tag: FontTag) -> Option<f32> {
    custom.0.iter().rev().find(|(t, _)| *t == tag).map(|(_, v)| v.0)
}

/// Returns the minimum `wght` axis coordinate considered natively bold.
///
/// Standard OpenType `wght` axes use the CSS 1..1000 scale (`axis.max >= 100`),
/// where SemiBold (`600`) and above are natively bold. Legacy AAT variable
/// fonts (such as macOS `Skia`, with `wght` in `0.48..3.2` and default `1.0`)
/// express weight as a multiplier around `default`, so we scale the standard
/// `600 / 400 = 1.5x` threshold relative to `axis.default` (or the midpoint
/// above `default` when `default <= 0`).
fn wght_bold_threshold(axis: &FontAxis) -> Option<f32> {
    if axis.max.0 >= 100.0 {
        Some(f32::from(FontWeight::SEMIBOLD.to_number()))
    } else if axis.max.0 > axis.default.0 {
        if axis.default.0 > 0.0 {
            Some(axis.default.0 * 1.5)
        } else {
            Some(axis.default.0 + 0.5 * (axis.max.0 - axis.default.0))
        }
    } else {
        None
    }
}

/// Whether `axes`/`static_weight`/`instance_variations` natively satisfy a bold
/// weight request, clamping `wght` into the font's declared axis range and
/// comparing against [`wght_bold_threshold`] before falling back to the static
/// face weight.
fn font_has_native_bold(
    axes: &[FontAxis],
    static_weight: FontWeight,
    instance_variations: &FontVariations,
) -> bool {
    let std_axes = StandardAxes::parse(axes);
    if let Some(axis) = std_axes.wght
        && let Some(threshold) = wght_bold_threshold(axis)
    {
        let wght = instance_variations
            .0
            .iter()
            .find(|(tag, _)| *tag == StandardAxes::WGHT)
            .map_or(axis.default, |(_, val)| val.clamp(axis));
        return wght.0 >= threshold;
    }
    static_weight >= FontWeight::SEMIBOLD
}

/// Whether `font` natively satisfies a bold weight request (`>= 600`).
fn has_native_bold(font: &FontInstance) -> bool {
    let info = font.font().info();
    font_has_native_bold(&info.axes, info.variant.weight, font.variations())
}

/// Whether `axes`/`static_style`/`instance_variations` natively satisfy an
/// italic or oblique request, clamping `ital`/`slnt` into the font's declared
/// axis range when supported before falling back to the static face style.
fn font_has_native_italic(
    axes: &[FontAxis],
    static_style: FontStyle,
    instance_variations: &FontVariations,
) -> bool {
    let std_axes = StandardAxes::parse(axes);
    if std_axes.ital.is_some() || std_axes.slnt.is_some() {
        if let Some(axis) = std_axes.ital {
            let ital = instance_variations
                .0
                .iter()
                .find(|(tag, _)| *tag == StandardAxes::ITAL)
                .map_or(axis.default, |(_, val)| val.clamp(axis));
            if ital.0 >= 0.5 {
                return true;
            }
        }
        if let Some(axis) = std_axes.slnt {
            let slnt = instance_variations
                .0
                .iter()
                .find(|(tag, _)| *tag == StandardAxes::SLNT)
                .map_or(axis.default, |(_, val)| val.clamp(axis));
            if slnt.0.abs() >= 1.0 {
                return true;
            }
        }
        return false;
    }
    matches!(static_style, FontStyle::Italic | FontStyle::Oblique)
}

/// Whether `font` natively satisfies an italic or oblique request.
fn has_native_italic(font: &FontInstance) -> bool {
    let info = font.font().info();
    font_has_native_italic(&info.axes, info.variant.style, font.variations())
}

/// Whether explicit user `text(variations: (wght: ...))` requested a weight
/// below the axis's bold threshold. Compares the unclamped user intent so an
/// explicit bold request (e.g. `wght: 700`) on a narrow-range font (e.g.
/// `wght` max `400`) is not mistaken for an intent to suppress bold synthesis.
fn axes_explicitly_suppress_bold(axes: &[FontAxis], custom: &FontVariations) -> bool {
    let std_axes = StandardAxes::parse(axes);
    let Some(axis) = std_axes.wght else { return false };
    let Some(threshold) = wght_bold_threshold(axis) else { return false };
    custom_variation_value(custom, StandardAxes::WGHT).is_some_and(|w| w < threshold)
}

fn explicitly_suppresses_bold(font: &FontInstance, custom: &FontVariations) -> bool {
    axes_explicitly_suppress_bold(&font.font().info().axes, custom)
}

/// Whether explicit user `text(variations: (ital: 0 / slnt: 0))` requested an
/// upright coordinate on a variable font with `ital`/`slnt`. Compares the
/// unclamped user intent so explicit slanted requests on narrow-range axes are
/// not mistaken for upright overrides.
fn axes_explicitly_suppress_italic(axes: &[FontAxis], custom: &FontVariations) -> bool {
    let std_axes = StandardAxes::parse(axes);
    let custom_ital = std_axes
        .ital
        .and_then(|_| custom_variation_value(custom, StandardAxes::ITAL));
    let custom_slnt = std_axes
        .slnt
        .and_then(|_| custom_variation_value(custom, StandardAxes::SLNT));
    let suppressed_ital = custom_ital.is_some_and(|v| v < 0.5);
    let suppressed_slnt = custom_slnt.is_some_and(|v| v.abs() < 1.0);
    let requested_ital = custom_ital.is_some_and(|v| v >= 0.5);
    let requested_slnt = custom_slnt.is_some_and(|v| v.abs() >= 1.0);
    (suppressed_ital || suppressed_slnt) && !requested_ital && !requested_slnt
}

fn explicitly_suppresses_italic(font: &FontInstance, custom: &FontVariations) -> bool {
    axes_explicitly_suppress_italic(&font.font().info().axes, custom)
}

/// Difference between non-breaking and normal space.
fn nbsp_delta(font: &FontInstance) -> Option<Em> {
    let space = font.ttf().glyph_index(' ')?.0;
    let nbsp = font.ttf().glyph_index('\u{00A0}')?.0;
    Some(font.x_advance(nbsp)? - font.x_advance(space)?)
}

/// Returns true if all glyphs in `glyphs` have ranges within the range `range`.
#[cfg(debug_assertions)]
fn assert_all_glyphs_in_range(glyphs: &[ShapedGlyph], text: &str, range: Range) {
    if glyphs
        .iter()
        .any(|g| g.range.start < range.start || g.range.end > range.end)
    {
        panic!("one or more glyphs in {text:?} fell out of range");
    }
}

/// Asserts that the ranges of `glyphs` is in the proper order according to
/// `dir`.
///
/// This asserts instead of returning a bool in order to provide a more
/// informative message when the invariant is violated.
#[cfg(debug_assertions)]
fn assert_glyph_ranges_in_order(glyphs: &[ShapedGlyph], dir: Dir) {
    if glyphs.is_empty() {
        return;
    }

    // Iterator::is_sorted and friends are unstable as of Rust 1.70.0
    for i in 0..(glyphs.len() - 1) {
        let a = &glyphs[i];
        let b = &glyphs[i + 1];
        let ord = a.range.start.cmp(&b.range.start);
        let ord = if dir.is_positive() { ord } else { ord.reverse() };
        if ord == std::cmp::Ordering::Greater {
            panic!(
                "glyph ranges should be monotonically {}, \
                 but found glyphs out of order:\n\n\
                 first: {a:#?}\nsecond: {b:#?}",
                if dir.is_positive() { "increasing" } else { "decreasing" },
            );
        }
    }
}

// The CJK punctuation that can appear at the beginning or end of a line.
pub const BEGIN_PUNCT_PAT: &[char] =
    &['“', '‘', '《', '〈', '（', '『', '「', '【', '〖', '〔', '［', '｛'];
pub const END_PUNCT_PAT: &[char] = &[
    '”', '’', '，', '．', '。', '、', '：', '；', '》', '〉', '）', '』', '」', '】',
    '〗', '〕', '］', '｝', '？', '！',
];

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum CjkPunctStyle {
    /// Standard GB/T 15834-2011, used mostly in mainland China.
    Gb,
    /// Standard by Taiwan Ministry of Education, used in Taiwan and Hong Kong.
    Cns,
    /// Standard JIS X 4051, used in Japan.
    Jis,
}

pub fn cjk_punct_style(lang: Lang, region: Option<Region>) -> CjkPunctStyle {
    match (lang, region.as_ref().map(Region::as_str)) {
        (Lang::CHINESE, Some("TW" | "HK")) => CjkPunctStyle::Cns,
        (Lang::JAPANESE, _) => CjkPunctStyle::Jis,
        // zh-CN, zh-SG, zh-MY use GB-style punctuation,
        _ => CjkPunctStyle::Gb,
    }
}

/// Whether the glyph is a space.
fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\u{00A0}' | '　')
}

/// Whether the glyph is part of Chinese or Japanese script (i.e. CJ, not CJK).
pub fn is_of_cj_script(c: char) -> bool {
    is_cj_script(c, c.script())
}

/// Whether the glyph is part of Chinese or Japanese script (i.e. CJ, not CJK).
/// The function is dedicated to typesetting Chinese or Japanese, which do not
/// have spaces between words, so K is not checked here.
fn is_cj_script(c: char, script: Script) -> bool {
    use Script::*;
    // U+30FC: Katakana-Hiragana Prolonged Sound Mark
    matches!(script, Hiragana | Katakana | Han) || c == '\u{30FC}'
}

/// See <https://www.w3.org/TR/clreq/#punctuation_width_adjustment>
fn is_cjk_left_aligned_punctuation(
    c: char,
    x_advance: Em,
    stretchability: (Em, Em),
    style: CjkPunctStyle,
) -> bool {
    use CjkPunctStyle::*;

    // CJK quotation marks shares codepoints with latin quotation marks.
    // But only the CJK ones have full width.
    if matches!(c, '”' | '’') && x_advance + stretchability.1 == Em::one() {
        return true;
    }

    if matches!(style, Gb | Jis) && matches!(c, '，' | '。' | '．' | '、' | '：' | '；')
    {
        return true;
    }

    if matches!(style, Gb) && matches!(c, '？' | '！') {
        // In GB style, exclamations and question marks are also left aligned
        // and can be adjusted. Note that they are not adjustable in other
        // styles.
        return true;
    }

    // See appendix A.3 https://www.w3.org/TR/clreq/#tables_of_chinese_punctuation_marks
    matches!(c, '》' | '）' | '』' | '」' | '】' | '〗' | '〕' | '〉' | '］' | '｝')
}

/// See <https://www.w3.org/TR/clreq/#punctuation_width_adjustment>
fn is_cjk_right_aligned_punctuation(
    c: char,
    x_advance: Em,
    stretchability: (Em, Em),
) -> bool {
    // CJK quotation marks shares codepoints with latin quotation marks.
    // But only the CJK ones have full width.
    if matches!(c, '“' | '‘') && x_advance + stretchability.0 == Em::one() {
        return true;
    }
    // See appendix A.3 https://www.w3.org/TR/clreq/#tables_of_chinese_punctuation_marks
    matches!(c, '《' | '（' | '『' | '「' | '【' | '〖' | '〔' | '〈' | '［' | '｛')
}

/// See <https://www.w3.org/TR/clreq/#punctuation_width_adjustment>
fn is_cjk_center_aligned_punctuation(c: char, style: CjkPunctStyle) -> bool {
    if matches!(style, CjkPunctStyle::Cns)
        && matches!(c, '，' | '。' | '．' | '、' | '：' | '；')
    {
        return true;
    }

    // U+30FB: Katakana Middle Dot
    // U+00B7: Middle Dot
    matches!(c, '\u{30FB}' | '\u{00B7}')
}

/// Whether the glyph is justifiable.
///
/// Quotations in latin script and CJK are unfortunately the same codepoint
/// (U+2018, U+2019, U+201C, U+201D), but quotations in Chinese must be
/// fullwidth. This heuristics can therefore fail for monospace latin fonts.
/// However, since monospace fonts are usually not justified this edge case
/// should be rare enough.
fn is_justifiable(
    c: char,
    script: Script,
    x_advance: Em,
    stretchability: (Em, Em),
) -> bool {
    // punctuation style is not relevant here.
    let style = CjkPunctStyle::Gb;
    is_space(c)
        || is_cj_script(c, script)
        || is_cjk_left_aligned_punctuation(c, x_advance, stretchability, style)
        || is_cjk_right_aligned_punctuation(c, x_advance, stretchability)
        || is_cjk_center_aligned_punctuation(c, style)
}

#[cfg(test)]
mod tests {
    use comemo::Track;
    use typst_library::diag::{FileError, FileResult};
    use typst_library::engine::{Route, Sink, Traced};
    use typst_library::foundations::{
        Bytes, Datetime, Duration, Module, NativeRuleMap, Regex, Styles,
    };
    use typst_library::introspection::EmptyIntrospector;
    use typst_library::routines::Routines;
    use typst_library::text::{Covers, Font, FontBook, FontList};
    use typst_library::{Library, LibraryBuilder};
    use typst_syntax::{FileId, RootedPath, Source, VirtualPath, VirtualRoot};
    use typst_utils::{LazyHash, Protected};

    use super::*;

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

    /// Minimal in-memory world backed by embedded test fonts.
    struct TestWorld {
        library: LazyHash<Library>,
        book: LazyHash<FontBook>,
        fonts: Vec<Font>,
        main: FileId,
    }

    impl TestWorld {
        fn new() -> Self {
            let fonts: Vec<Font> = typst_assets::fonts()
                .flat_map(|blob| Font::iter(Bytes::new(blob)))
                .collect();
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

    impl World for TestWorld {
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

    fn measure_empty(
        world: &TestWorld,
        families: Vec<FontFamily>,
        fallback: bool,
    ) -> (Abs, Abs) {
        let mut styles = Styles::new();
        styles.set(TextElem::font, FontList::new(families).unwrap());
        styles.set(TextElem::fallback, fallback);
        styles.set(TextElem::size, typst_library::text::TextSize(Abs::pt(12.0).into()));

        let chain = StyleChain::new(&styles);
        let shaped = ShapedText {
            base: 0,
            text: "",
            dir: Dir::LTR,
            lang: Lang::ENGLISH,
            region: None,
            styles: chain,
            variant: FontVariant::default(),
            glyphs: Glyphs::from_slice(&[]),
        };

        let introspector = EmptyIntrospector;
        let traced = Traced::default();
        let mut sink = Sink::new();
        let engine = Engine {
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

        shaped.measure(&engine)
    }

    #[test]
    fn measure_empty_skips_restricted_covers_fonts() {
        let world = TestWorld::new();
        let mono = "DejaVu Sans Mono";
        let serif = "Libertinus Serif";

        let mono_metrics = measure_empty(&world, vec![FontFamily::new(mono)], false);
        let serif_metrics = measure_empty(&world, vec![FontFamily::new(serif)], false);
        assert_ne!(
            mono_metrics, serif_metrics,
            "test fonts ({mono}, {serif}) must have distinct vertical metrics"
        );

        // With `covers: "latin-in-cjk"` on the first font, empty-line height must
        // use the unrestricted base font rather than the restricted covers font.
        let latin_in_cjk_mixed = measure_empty(
            &world,
            vec![
                FontFamily::with_coverage(mono, Some(Covers::LatinInCjk)),
                FontFamily::new(serif),
            ],
            false,
        );
        assert_eq!(latin_in_cjk_mixed, serif_metrics);

        // Same for regex-restricted `covers`.
        let regex_mixed = measure_empty(
            &world,
            vec![
                FontFamily::with_coverage(
                    mono,
                    Some(Covers::Regex(Regex::new("[0-9]").unwrap())),
                ),
                FontFamily::new(serif),
            ],
            false,
        );
        assert_eq!(regex_mixed, serif_metrics);

        // Missing unrestricted entries between restricted and available base fonts
        // are skipped cleanly.
        let with_missing_base = measure_empty(
            &world,
            vec![
                FontFamily::with_coverage(mono, Some(Covers::LatinInCjk)),
                FontFamily::new("NonExistent Font Family"),
                FontFamily::new(serif),
            ],
            false,
        );
        assert_eq!(with_missing_base, serif_metrics);
    }

    #[test]
    fn measure_empty_falls_back_to_first_covers_font_when_all_restricted() {
        let world = TestWorld::new();
        let mono = "DejaVu Sans Mono";
        let serif = "Libertinus Serif";

        let mono_metrics = measure_empty(&world, vec![FontFamily::new(mono)], false);
        let serif_metrics = measure_empty(&world, vec![FontFamily::new(serif)], false);
        assert_ne!(mono_metrics, serif_metrics);

        // When every explicit font carries `covers` (with default `fallback: true`
        // or `fallback: false`), fall back to the first available explicit font
        // rather than letting built-in fallbacks (`Libertinus Serif`) preempt it.
        for fallback in [false, true] {
            let all_restricted = measure_empty(
                &world,
                vec![
                    FontFamily::with_coverage(mono, Some(Covers::LatinInCjk)),
                    FontFamily::with_coverage(
                        serif,
                        Some(Covers::Regex(Regex::new("[0-9]").unwrap())),
                    ),
                ],
                fallback,
            );
            assert_eq!(all_restricted, mono_metrics);

            // A single explicit font with a full-coverage regex retains its own
            // metrics under both `fallback: false` and default `fallback: true`.
            let full_coverage_regex = measure_empty(
                &world,
                vec![FontFamily::with_coverage(
                    mono,
                    Some(Covers::Regex(Regex::new(r"[\s\S]").unwrap())),
                )],
                fallback,
            );
            assert_eq!(full_coverage_regex, mono_metrics);
        }

        // Missing first restricted font falls through to the next available restricted font.
        let first_missing_restricted = measure_empty(
            &world,
            vec![
                FontFamily::with_coverage(
                    "NonExistent Font Family",
                    Some(Covers::LatinInCjk),
                ),
                FontFamily::with_coverage(
                    serif,
                    Some(Covers::Regex(Regex::new("[0-9]").unwrap())),
                ),
            ],
            false,
        );
        assert_eq!(first_missing_restricted, serif_metrics);

        // When no explicit font is available at all, built-in fallback is still used
        // if enabled, and returns zero if disabled.
        let builtin_fallback = measure_empty(
            &world,
            vec![FontFamily::with_coverage(
                "NonExistent Font Family",
                Some(Covers::LatinInCjk),
            )],
            true,
        );
        assert_eq!(builtin_fallback, serif_metrics);

        let no_fallback = measure_empty(
            &world,
            vec![FontFamily::with_coverage(
                "NonExistent Font Family",
                Some(Covers::LatinInCjk),
            )],
            false,
        );
        assert_eq!(no_fallback, (Abs::zero(), Abs::zero()));
    }

    #[test]
    fn measure_empty_preserves_first_font_when_no_covers() {
        let world = TestWorld::new();
        let mono = "DejaVu Sans Mono";
        let serif = "Libertinus Serif";

        let mono_metrics = measure_empty(&world, vec![FontFamily::new(mono)], false);
        let serif_metrics = measure_empty(&world, vec![FontFamily::new(serif)], false);
        assert_ne!(mono_metrics, serif_metrics);

        assert_eq!(
            measure_empty(
                &world,
                vec![FontFamily::new(mono), FontFamily::new(serif)],
                true,
            ),
            mono_metrics,
        );
        assert_eq!(
            measure_empty(
                &world,
                vec![FontFamily::new(serif), FontFamily::new(mono)],
                true,
            ),
            serif_metrics,
        );
    }

    impl TestWorld {
        fn with_editor_metadata() -> Self {
            let mut world = Self::new();
            world.library = LazyHash::new(
                LibraryBuilder::from_routines(&TEST_ROUTINES)
                    .with_features(typst_library::Features::from_iter([
                        CompilerFeature::EditorMetadata,
                    ]))
                    .build(),
            );
            world
        }

        fn regular_only() -> Self {
            let fonts: Vec<Font> = typst_assets::fonts()
                .flat_map(|blob| Font::iter(Bytes::new(blob)))
                .filter(|font| {
                    let v = font.info().variant;
                    v.weight == FontWeight::REGULAR && v.style == FontStyle::Normal
                })
                .collect();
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

    fn with_engine<R>(world: &TestWorld, f: impl FnOnce(&mut Engine) -> R) -> R {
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
        f(&mut engine)
    }

    fn build_shaped_frame(world: &TestWorld, text: &str, styles: &Styles) -> Frame {
        with_engine(world, |engine| {
            let chain = StyleChain::new(styles);
            let shaped = shape(engine, 0, text, chain, Dir::LTR, Lang::ENGLISH, None);
            let spans = SpanMapper::new();
            shaped.build(engine, text, &spans, &[], 0.0, Abs::zero(), None, 0, None)
        })
    }

    fn collect_text_and_shapes(
        frame: &Frame,
        inherited_skew: bool,
        texts: &mut Vec<(TextItem, bool)>,
        shape_skews: &mut Vec<bool>,
    ) {
        for (_, item) in frame.items() {
            match item {
                FrameItem::Group(group) => {
                    let skewed = inherited_skew || group.transform.kx.get().abs() > 0.1;
                    collect_text_and_shapes(&group.frame, skewed, texts, shape_skews);
                }
                FrameItem::Text(text) => texts.push((text.clone(), inherited_skew)),
                FrameItem::Shape(..) => shape_skews.push(inherited_skew),
                _ => {}
            }
        }
    }

    #[test]
    fn text_synthesize_adaptive_bold_italic_decorations_and_overrides() {
        use smallvec::smallvec;
        use typst_library::foundations::{ShowSet, Smart};
        use typst_library::math::EquationElem;
        use typst_library::text::{Decoration, TextSize, TextSynthesize};
        use typst_library::visualize::{Color, Paint, Stroke};

        let single_face = TestWorld::regular_only();
        let full_family = TestWorld::new();
        let red: Paint = Color::from_u8(0xe6, 0x00, 0x12, 0xff).into();

        let make_styles = |synthesize: Option<TextSynthesize>,
                           explicit_stroke: Option<Stroke>,
                           with_underline: bool| {
            let mut styles = Styles::new();
            styles.set(
                TextElem::font,
                FontList::new(vec![FontFamily::new("Libertinus Serif")]).unwrap(),
            );
            styles.set(TextElem::fallback, false);
            styles.set(TextElem::size, TextSize(Abs::pt(14.0).into()));
            styles.set(TextElem::weight, FontWeight::BOLD);
            styles.set(TextElem::style, FontStyle::Italic);
            styles.set(TextElem::fill, red.clone());
            if let Some(synth) = synthesize {
                styles.set(TextElem::synthesize, synth);
            }
            if let Some(stroke) = explicit_stroke {
                styles.set(TextElem::stroke, Some(stroke));
            }
            if with_underline {
                styles.set(
                    TextElem::deco,
                    smallvec![Decoration {
                        line: DecoLine::Underline {
                            stroke: Default::default(),
                            offset: Smart::Auto,
                            evade: false,
                            background: false,
                        },
                        extent: Abs::zero(),
                    }],
                );
            }
            styles
        };

        // 1) Default (`none`): never synthesizes stroke or skew.
        let default_frame =
            build_shaped_frame(&single_face, "Probe", &make_styles(None, None, false));
        let (mut texts, mut shapes) = (Vec::new(), Vec::new());
        collect_text_and_shapes(&default_frame, false, &mut texts, &mut shapes);
        assert_eq!(texts.len(), 1);
        assert!(texts[0].0.stroke.is_none());
        assert!(!texts[0].1);

        // 2) `auto` on single-weight/single-style font: fill-matched 0.02857em stroke,
        // -15deg skew group on text, and unskewed underline shape outside the group.
        let synth_frame = build_shaped_frame(
            &single_face,
            "Probe",
            &make_styles(Some(TextSynthesize::AUTO), None, true),
        );
        let (mut texts, mut shapes) = (Vec::new(), Vec::new());
        collect_text_and_shapes(&synth_frame, false, &mut texts, &mut shapes);
        assert_eq!(texts.len(), 1);
        assert!(texts[0].1, "single-style font must be skewed");
        let stroke = texts[0].0.stroke.as_ref().expect("synthetic bold stroke");
        assert_eq!(stroke.paint, red);
        assert!(
            (stroke.thickness.to_pt() - 0.02857 * 14.0).abs() < 1e-4,
            "unexpected stroke thickness: {:?}",
            stroke.thickness
        );
        assert!(!shapes.is_empty(), "underline shape must be emitted");
        assert!(shapes.iter().all(|skewed| !*skewed), "underline must never be skewed");

        // 3) `auto` on full font family with native Bold Italic: zero synthetic stroke or skew.
        let native_frame = build_shaped_frame(
            &full_family,
            "Probe",
            &make_styles(Some(TextSynthesize::AUTO), None, false),
        );
        let (mut texts, mut shapes) = (Vec::new(), Vec::new());
        collect_text_and_shapes(&native_frame, false, &mut texts, &mut shapes);
        assert_eq!(texts.len(), 1);
        assert!(texts[0].0.stroke.is_none(), "native bold must not be stroked");
        assert!(!texts[0].1, "native italic must not be skewed");

        // 4) Explicit `text.stroke` is preserved (not overwritten by synthetic bold).
        let blue: Paint = Color::from_u8(0x00, 0x00, 0xff, 0xff).into();
        let explicit_stroke = Stroke {
            paint: Smart::Custom(blue.clone()),
            thickness: Smart::Custom(Abs::pt(1.5).into()),
            ..Default::default()
        };
        let explicit_frame = build_shaped_frame(
            &single_face,
            "Probe",
            &make_styles(Some(TextSynthesize::AUTO), Some(explicit_stroke), false),
        );
        let (mut texts, mut shapes) = (Vec::new(), Vec::new());
        collect_text_and_shapes(&explicit_frame, false, &mut texts, &mut shapes);
        assert_eq!(texts.len(), 1);
        let kept = texts[0].0.stroke.as_ref().expect("explicit stroke kept");
        assert_eq!(kept.paint, blue);
        assert!((kept.thickness.to_pt() - 1.5).abs() < 1e-4);
        assert!(texts[0].1, "italic synthesis still applies alongside explicit stroke");

        // 5) Selective `(bold: true, italic: false)` and `(bold: false, italic: true)`.
        let bold_only_frame = build_shaped_frame(
            &single_face,
            "Probe",
            &make_styles(Some(TextSynthesize::new(Some(true), Some(false))), None, false),
        );
        let (mut texts, mut shapes) = (Vec::new(), Vec::new());
        collect_text_and_shapes(&bold_only_frame, false, &mut texts, &mut shapes);
        assert!(texts[0].0.stroke.is_some());
        assert!(!texts[0].1);

        let italic_only_frame = build_shaped_frame(
            &single_face,
            "Probe",
            &make_styles(Some(TextSynthesize::new(Some(false), Some(true))), None, false),
        );
        let (mut texts, mut shapes) = (Vec::new(), Vec::new());
        collect_text_and_shapes(&italic_only_frame, false, &mut texts, &mut shapes);
        assert!(texts[0].0.stroke.is_none());
        assert!(texts[0].1);

        // 6) `EquationElem::show_set` turns off synthesis by default over outer `auto`.
        let outer = make_styles(Some(TextSynthesize::AUTO), None, false);
        let eq = typst_library::foundations::Packed::new(EquationElem::new(
            typst_library::foundations::Content::empty(),
        ));
        let outer_chain = StyleChain::new(&outer);
        let eq_styles = eq.show_set(outer_chain);
        let chained = outer_chain.chain(&eq_styles);
        assert_eq!(chained.get(TextElem::synthesize), TextSynthesize::NONE);

        // User override inside equation re-enables synthesis over `EquationElem::show_set`.
        let mut inner_auto = Styles::new();
        inner_auto.set(TextElem::synthesize, TextSynthesize::AUTO);
        let re_enabled = chained.chain(&inner_auto);
        assert_eq!(re_enabled.get(TextElem::synthesize), TextSynthesize::AUTO);
    }

    #[test]
    fn variable_font_axis_detection_clamps_ranges_and_respects_custom_overrides() {
        use smallvec::smallvec;
        use typst_library::text::AxisValue;

        let axis = |tag: FontTag, min: f32, default: f32, max: f32| FontAxis {
            tag,
            min: AxisValue(min),
            default: AxisValue(default),
            max: AxisValue(max),
        };
        let vars = |entries: &[(FontTag, f32)]| {
            FontVariations(entries.iter().map(|&(t, v)| (t, AxisValue(v))).collect())
        };

        // Full `wght` axis (100..900): 700 is native bold, 400 is not.
        let full_wght = [axis(StandardAxes::WGHT, 100.0, 400.0, 900.0)];
        assert!(font_has_native_bold(
            &full_wght,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        assert!(!font_has_native_bold(
            &full_wght,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 400.0)]),
        ));

        // Limited `wght` axis (100..500): clamped at 500 -> lacks native bold even if 700 requested,
        // and explicit `wght: 700` intent must NOT suppress bold synthesis (whereas `wght: 400` does).
        let narrow_wght = [axis(StandardAxes::WGHT, 100.0, 400.0, 500.0)];
        assert!(!font_has_native_bold(
            &narrow_wght,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        assert!(!axes_explicitly_suppress_bold(
            &narrow_wght,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        assert!(axes_explicitly_suppress_bold(
            &narrow_wght,
            &vars(&[(StandardAxes::WGHT, 400.0)]),
        ));
        // Narrow axis capped at 400 (e.g. macOS SF Rail Numeric) behaves identically.
        let capped_400 = [axis(StandardAxes::WGHT, 100.0, 400.0, 400.0)];
        assert!(!font_has_native_bold(
            &capped_400,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        assert!(!axes_explicitly_suppress_bold(
            &capped_400,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        assert!(axes_explicitly_suppress_bold(
            &capped_400,
            &vars(&[(StandardAxes::WGHT, 400.0)]),
        ));

        // Legacy AAT multiplicative `wght` axis (e.g. macOS Skia: 0.48..3.2, def=1.0, Bold=1.95, Black=3.2).
        let aat_skia = [axis(StandardAxes::WGHT, 0.48, 1.0, 3.2)];
        // Implicit `#strong` clamps 700.0 -> 3.2 (Black), which is native bold.
        assert!(font_has_native_bold(
            &aat_skia,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        // Explicit `variations: (wght: 3.2)` and `(wght: 1.95)` are native bold, not suppressed.
        assert!(font_has_native_bold(
            &aat_skia,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 3.2)]),
        ));
        assert!(font_has_native_bold(
            &aat_skia,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 1.95)]),
        ));
        assert!(!axes_explicitly_suppress_bold(
            &aat_skia,
            &vars(&[(StandardAxes::WGHT, 3.2)]),
        ));
        assert!(!axes_explicitly_suppress_bold(
            &aat_skia,
            &vars(&[(StandardAxes::WGHT, 1.95)]),
        ));
        // Regular (`1.0`) is not bold and explicitly suppresses synthesis when passed by the user.
        assert!(!font_has_native_bold(
            &aat_skia,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 1.0)]),
        ));
        assert!(axes_explicitly_suppress_bold(
            &aat_skia,
            &vars(&[(StandardAxes::WGHT, 1.0)]),
        ));
        // Light-only AAT axis (0.48..1.2, def=1.0) lacks bold even when clamped to max.
        let aat_light_only = [axis(StandardAxes::WGHT, 0.48, 1.0, 1.2)];
        assert!(!font_has_native_bold(
            &aat_light_only,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        // Degenerate AAT axis (1.0..1.0) falls back to static face weight.
        let aat_degenerate = [axis(StandardAxes::WGHT, 1.0, 1.0, 1.0)];
        assert!(!font_has_native_bold(
            &aat_degenerate,
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        assert!(font_has_native_bold(
            &aat_degenerate,
            FontWeight::BOLD,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));

        // Static font ignores stray `wght` variation entries.
        assert!(!font_has_native_bold(
            &[],
            FontWeight::REGULAR,
            &vars(&[(StandardAxes::WGHT, 700.0)]),
        ));
        assert!(!axes_explicitly_suppress_bold(
            &[],
            &vars(&[(StandardAxes::WGHT, 400.0)]),
        ));

        // Explicit custom `wght: 400` suppresses bold synthesis on a VF with `wght`.
        assert!(axes_explicitly_suppress_bold(
            &full_wght,
            &vars(&[(StandardAxes::WGHT, 400.0)]),
        ));
        assert!(!axes_explicitly_suppress_bold(
            &full_wght,
            &vars(&[(StandardAxes::WGHT, 400.0), (StandardAxes::WGHT, 700.0)]),
        ));

        // `ital` and `slnt` axes.
        let ital_axis = [axis(StandardAxes::ITAL, 0.0, 0.0, 1.0)];
        assert!(font_has_native_italic(
            &ital_axis,
            FontStyle::Normal,
            &vars(&[(StandardAxes::ITAL, 1.0)]),
        ));
        assert!(!font_has_native_italic(
            &ital_axis,
            FontStyle::Normal,
            &vars(&[(StandardAxes::ITAL, 0.0)]),
        ));
        assert!(axes_explicitly_suppress_italic(
            &ital_axis,
            &vars(&[(StandardAxes::ITAL, 0.0)]),
        ));

        let slnt_axis = [axis(StandardAxes::SLNT, -12.0, 0.0, 0.0)];
        assert!(font_has_native_italic(
            &slnt_axis,
            FontStyle::Normal,
            &vars(&[(StandardAxes::SLNT, -10.0)]),
        ));
        assert!(!font_has_native_italic(
            &slnt_axis,
            FontStyle::Normal,
            &vars(&[(StandardAxes::SLNT, -0.5)]),
        ));
        assert!(axes_explicitly_suppress_italic(
            &slnt_axis,
            &vars(&[(StandardAxes::SLNT, 0.0)]),
        ));

        // Separate italic VF with only `wght` axis falls back to static `FontStyle::Italic`.
        assert!(font_has_native_italic(
            &full_wght,
            FontStyle::Italic,
            &FontVariations(smallvec![]),
        ));
        assert!(!font_has_native_italic(
            &full_wght,
            FontStyle::Normal,
            &FontVariations(smallvec![]),
        ));
    }

    #[test]
    fn editor_metadata_clusters_tile_advance_cells_and_coalesce_across_runs() {
        use typst_library::introspection::Locator;
        use typst_library::layout::FixedAlignment;
        use typst_library::model::{JustificationLimits, Linebreaks};
        use typst_library::text::{Costs, TextSize};
        use typst_syntax::Span;

        use crate::inline::line::LogicalIndex;
        use crate::inline::{
            CollectedLinebreak, Config, Item, Line as InlineLine, Preparation, commit,
        };

        let world = TestWorld::with_editor_metadata();
        let mut styles = Styles::new();
        styles.set(
            TextElem::font,
            FontList::new(vec![FontFamily::new("Libertinus Serif")]).unwrap(),
        );
        styles.set(TextElem::size, TextSize(Abs::pt(12.0).into()));
        let chain = StyleChain::new(&styles);
        let spans = SpanMapper::new();

        type MutateFn = fn(&mut [ShapedGlyph]);
        let cases: &[(&str, &str, &[usize], f64, usize, MutateFn)] = &[
            ("positive-x-offset", "abcd", &[], 0.0, 4, |gs| {
                gs[1].x_offset += Em::new(0.25);
                gs[1].x_advance += Em::new(0.25);
            }),
            ("negative-shrink-left", "abcd", &[], 0.0, 4, |gs| {
                gs[0].x_advance = Em::one();
                gs[0].adjustability.shrinkability.0 = Em::new(0.5);
                gs[0].shrink_left(Em::new(0.5));
            }),
            ("negative-justification-left", "abcd", &[], -0.5, 4, |gs| {
                gs[1].x_advance = Em::one();
                gs[1].adjustability.shrinkability.0 = Em::new(0.5);
            }),
            ("gpos-and-script-x-offset", "q\u{0301}b", &[0, 3, 4], 0.0, 2, |gs| {
                assert_eq!(gs.len(), 3, "expected decomposed q + combining acute + b");
                assert_eq!(gs[1].range, gs[0].range);
                gs[0].x_offset = Em::new(0.15);
                gs[1].x_offset = Em::new(-0.35);
            }),
            ("intra-run-coalesce", "ab", &[0, 2], 0.0, 1, |gs| {
                gs[0].x_offset = Em::new(-0.4);
            }),
        ];

        with_engine(&world, |engine| {
            for &(label, text, bounds, ratio, expected_len, mutate) in cases {
                let mut shaped =
                    shape(engine, 0, text, chain, Dir::LTR, Lang::ENGLISH, None);
                mutate(shaped.glyphs.to_mut());
                let frame = shaped.build(
                    engine,
                    text,
                    &spans,
                    bounds,
                    ratio,
                    Abs::zero(),
                    None,
                    0,
                    None,
                );
                let meta = frame.text_run_meta().expect("text_run_meta");
                assert_eq!(meta.clusters.len(), expected_len, "{label}: cluster count");
                assert!(meta.clusters[0].x.to_pt().abs() < 1e-6, "{label}: x0 != 0");
                for c in &meta.clusters {
                    assert!(c.width > Abs::zero(), "{label}: non-positive width {c:?}");
                }
                for pair in meta.clusters.windows(2) {
                    let gap = (pair[1].x - (pair[0].x + pair[0].width)).to_pt();
                    assert!(gap.abs() < 1e-6, "{label}: gap {gap}pt between {pair:?}");
                }
                let last = meta.clusters.last().unwrap();
                assert!(((last.x + last.width) - frame.width()).to_pt().abs() < 1e-6);
            }

            // Cross-run `coalesce_line_text_runs` (`x_delta > 0`) and `LinebreakAnchor.x`
            // alignment when opposing `x_offset` shifts exceed `merge_cluster_into`'s 0.25pt tol.
            let full_text = "ab";
            let mut run0 =
                shape(engine, 0, &full_text[0..1], chain, Dir::LTR, Lang::ENGLISH, None);
            let mut run1 =
                shape(engine, 1, &full_text[1..2], chain, Dir::LTR, Lang::ENGLISH, None);
            run0.glyphs.to_mut()[0].x_offset = Em::new(-0.4);
            run1.glyphs.to_mut()[0].x_offset = Em::new(0.4);
            let total_w = run0.width() + run1.width();
            let mut line = InlineLine::empty();
            line.width = total_w;
            line.linebreak = Some(0);
            line.items.push(Item::Text(run0), LogicalIndex::from_item_index(0));
            line.items.push(Item::Text(run1), LogicalIndex::from_item_index(1));
            let config = Config {
                justify: false,
                linebreaks: Linebreaks::Simple,
                first_line_indent: Abs::zero(),
                hanging_indent: Abs::zero(),
                align: FixedAlignment::Start,
                font_size: Abs::pt(12.0),
                dir: Dir::LTR,
                hyphenate: None,
                lang: Some(Lang::ENGLISH),
                fallback: true,
                cjk_latin_spacing: false,
                costs: Costs::default(),
                justification_limits: JustificationLimits::default(),
                numbering_marker: None,
            };
            let prep = Preparation {
                text: full_text,
                config: &config,
                bidi: None,
                items: Vec::new(),
                indices: Vec::new(),
                spans: SpanMapper::new(),
                linebreaks: vec![CollectedLinebreak {
                    offset: 2,
                    span: Span::detached(),
                    styles: chain,
                }],
                grapheme_boundaries: vec![0, 2],
            };
            let mut locator = Locator::root().split();
            let committed =
                commit(engine, &prep, &line, total_w, Abs::pt(200.0), &mut locator)
                    .unwrap();
            let run_metas: Vec<&TextRunMetadata> = committed
                .items()
                .filter_map(|(_, item)| match item {
                    FrameItem::Group(g) => g.frame.text_run_meta(),
                    _ => None,
                })
                .collect();
            assert_eq!(run_metas.len(), 2);
            assert_eq!(run_metas[0].clusters.len(), 1);
            assert!(run_metas[1].clusters.is_empty(), "second run must be absorbed");
            let merged = &run_metas[0].clusters[0];
            assert!(merged.x.to_pt().abs() < 1e-6);
            assert!((merged.width - total_w).to_pt().abs() < 1e-6);
            let lb = committed.line_meta().and_then(|m| m.linebreak).expect("linebreak");
            assert!(((merged.x + merged.width) - lb.x).to_pt().abs() < 1e-6);
        });
    }
}
