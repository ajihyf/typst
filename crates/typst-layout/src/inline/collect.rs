use az::SaturatingAs;
use ecow::EcoVec;
use typst_library::Feature;
use typst_library::diag::warning;
use typst_library::foundations::{Packed, Resolve};
use typst_library::introspection::{SplitLocator, Tag, TagElem};
use typst_library::layout::{
    Abs, BoxElem, ClusterSpan, Dir, Fr, Frame, HElem, InlineElem, InlineItem, Sizing,
    Spacing,
};
use typst_library::routines::Pair;
use typst_library::text::{
    LinebreakElem, SmartQuoteElem, SmartQuoter, SmartQuotes, SpaceElem, TextElem,
    is_default_ignorable,
};
use typst_syntax::Span;
use typst_utils::Numeric;

use super::*;
use crate::modifiers::{FrameModifiers, FrameModify, layout_and_modify};

// The characters by which spacing, inline content and pins are replaced in the
// full text.
const SPACING_REPLACE: &str = " "; // Space
const OBJ_REPLACE: &str = "\u{FFFC}"; // Object Replacement Character

// Unicode BiDi control characters.
const LTR_EMBEDDING: &str = "\u{202A}";
const RTL_EMBEDDING: &str = "\u{202B}";
const POP_EMBEDDING: &str = "\u{202C}";
const LTR_ISOLATE: &str = "\u{2066}";
const POP_ISOLATE: &str = "\u{2069}";

/// A prepared item in a inline layout.
#[derive(Debug)]
pub enum Item<'a> {
    /// A shaped text run with consistent style and direction.
    Text(ShapedText<'a>),
    /// Absolute spacing between other items, and whether it is weak.
    Absolute(Abs, bool),
    /// Fractional spacing between other items.
    Fractional(Fr, Option<(&'a Packed<BoxElem>, Locator<'a>, StyleChain<'a>)>),
    /// Layouted inline-level content.
    Frame(Frame),
    /// A tag.
    Tag(&'a Tag),
    /// An item that is invisible and needs to be skipped, e.g. a Unicode
    /// isolate.
    Skip(&'static str),
}

impl<'a> Item<'a> {
    /// Whether this is a tag item.
    pub fn is_tag(&self) -> bool {
        matches!(self, Self::Tag(_))
    }

    /// If this a text item, return it.
    pub fn text(&self) -> Option<&ShapedText<'a>> {
        match self {
            Self::Text(shaped) => Some(shaped),
            _ => None,
        }
    }

    /// If this a text item, return it mutably.
    pub fn text_mut(&mut self) -> Option<&mut ShapedText<'a>> {
        match self {
            Self::Text(shaped) => Some(shaped),
            _ => None,
        }
    }

    /// Return the textual representation of this item: Either just itself (for
    /// a text item) or a replacement string (for any other item).
    pub fn textual(&self) -> &str {
        match self {
            Self::Text(shaped) => shaped.text,
            Self::Absolute(_, _) | Self::Fractional(_, _) => SPACING_REPLACE,
            Self::Frame(_) => OBJ_REPLACE,
            Self::Tag(_) => "",
            Self::Skip(s) => s,
        }
    }

    /// The text length of the item.
    pub fn textual_len(&self) -> usize {
        self.textual().len()
    }

    /// The natural layouted width of the item.
    pub fn natural_width(&self) -> Abs {
        match self {
            Self::Text(shaped) => shaped.width(),
            Self::Absolute(v, _) => *v,
            Self::Frame(frame) => frame.width(),
            Self::Fractional(_, _) | Self::Tag(_) => Abs::zero(),
            Self::Skip(_) => Abs::zero(),
        }
    }
}

/// An item or not-yet shaped text. We can't shape text until we have collected
/// all items because only then we can compute BiDi, and we need to split shape
/// runs at level boundaries.
#[derive(Debug)]
pub enum Segment<'a> {
    /// One or multiple collapsed text children. Stores how long the segment is
    /// (in bytes of the full text string).
    Text(usize, StyleChain<'a>),
    /// An already prepared item.
    Item(Item<'a>),
}

impl Segment<'_> {
    /// The text length of the item.
    pub fn textual_len(&self) -> usize {
        match self {
            Self::Text(len, _) => *len,
            Self::Item(item) => item.textual_len(),
        }
    }
}

/// A recorded `LinebreakElem` collected when [`Feature::EditorMetadata`] is enabled.
#[derive(Debug, Clone, Copy)]
pub struct CollectedLinebreak<'a> {
    /// Byte offset of the linebreak character in the collected paragraph string.
    pub offset: usize,
    /// Source span of the `LinebreakElem`.
    pub span: Span,
    /// Style chain active at the `LinebreakElem`.
    pub styles: StyleChain<'a>,
}

/// Collects all text into one string and a collection of segments that
/// correspond to pieces of that string. This also performs string-level
/// preprocessing like case transformations.
#[typst_macros::time]
pub fn collect<'a>(
    children: &[Pair<'a>],
    engine: &mut Engine<'_>,
    locator: &mut SplitLocator<'a>,
    config: &Config,
    region: Size,
) -> SourceResult<(String, Vec<Segment<'a>>, SpanMapper, Vec<CollectedLinebreak<'a>>)> {
    let record_editor_meta = engine.library.features.is_enabled(Feature::EditorMetadata);
    let mut collector = Collector::new(2 + children.len());
    let mut quoter = SmartQuoter::new();

    if !config.first_line_indent.is_zero() {
        collector.push_item(Item::Absolute(config.first_line_indent, false));
        collector.spans.push(1, Span::detached());
    }

    if !config.hanging_indent.is_zero() {
        collector.push_item(Item::Absolute(-config.hanging_indent, false));
        collector.spans.push(1, Span::detached());
    }

    for &(child, styles) in children {
        let prev_len = collector.full.len();
        let mut pushed_spans = false;

        if child.is::<SpaceElem>() {
            collector.push_text(" ", styles);
        } else if let Some(elem) = child.to_packed::<TextElem>() {
            let dir = styles.resolve(TextElem::dir);
            let embed_prefix = if dir != config.dir {
                match dir {
                    Dir::LTR => Some(LTR_EMBEDDING),
                    Dir::RTL => Some(RTL_EMBEDDING),
                    _ => None,
                }
            } else {
                None
            };
            let mut body_len = 0usize;
            collector.build_text(styles, |full| {
                if let Some(prefix) = embed_prefix {
                    // Insert "Explicit Directional Embedding".
                    full.push_str(prefix);
                }

                let body_start = full.len();
                if let Some(case) = styles.get(TextElem::case) {
                    full.push_str(&case.apply(&elem.text));
                } else {
                    full.push_str(&elem.text);
                }
                body_len = full.len() - body_start;

                if dir != config.dir {
                    // Insert "Pop Directional Formatting".
                    full.push_str(POP_EMBEDDING);
                }
            });
            if record_editor_meta && dir != config.dir {
                if let Some(prefix) = embed_prefix {
                    collector.spans.push(prefix.len(), Span::detached());
                }
                collector.spans.push(body_len, child.span());
                collector.spans.push(POP_EMBEDDING.len(), Span::detached());
                pushed_spans = true;
            }
        } else if let Some(elem) = child.to_packed::<HElem>() {
            if elem.amount.is_zero() {
                continue;
            }

            collector.push_item(match elem.amount {
                Spacing::Fr(fr) => Item::Fractional(fr, None),
                Spacing::Rel(rel) => Item::Absolute(
                    rel.resolve(styles).relative_to(region.x),
                    elem.weak.get(styles),
                ),
            });
        } else if let Some(elem) = child.to_packed::<LinebreakElem>() {
            if record_editor_meta {
                collector.linebreaks.push(CollectedLinebreak {
                    offset: collector.full.len(),
                    span: elem.span(),
                    styles,
                });
            }
            collector.push_text(
                if elem.justify.get(styles) { "\u{2028}" } else { "\n" },
                styles,
            );
        } else if let Some(elem) = child.to_packed::<SmartQuoteElem>() {
            let double = elem.double.get(styles);
            if elem.enabled.get(styles) {
                let quotes = SmartQuotes::get(
                    elem.quotes.get_ref(styles),
                    styles.get(TextElem::lang),
                    styles.get(TextElem::region),
                    elem.alternative.get(styles),
                );
                let before =
                    collector.full.chars().rev().find(|&c| !is_default_ignorable(c));
                let quote = quoter.quote(before, &quotes, double);
                collector.push_text(quote, styles);
            } else {
                collector.push_text(SmartQuotes::fallback(double), styles);
            }
            if record_editor_meta {
                let len = collector.full.len() - prev_len;
                collector.spans.push_atomic(len, child.span());
                pushed_spans = true;
            }
        } else if let Some(elem) = child.to_packed::<InlineElem>() {
            collector.push_item(Item::Skip(LTR_ISOLATE));

            for item in elem.layout(engine, locator.next(&elem.span()), styles, region)? {
                match item {
                    InlineItem::Space(space, weak) => {
                        collector.push_item(Item::Absolute(space, weak));
                    }
                    InlineItem::Frame(mut frame) => {
                        frame.modify(&FrameModifiers::get_in(styles));
                        apply_shift(&engine.world, &mut frame, styles);
                        collector.push_item(Item::Frame(frame));
                    }
                }
            }

            collector.push_item(Item::Skip(POP_ISOLATE));
        } else if let Some(elem) = child.to_packed::<BoxElem>() {
            let loc = locator.next(&elem.span());
            if let Sizing::Fr(v) = elem.width.get(styles) {
                collector.push_item(Item::Fractional(v, Some((elem, loc, styles))));
            } else {
                let mut frame = layout_and_modify(styles, |styles| {
                    layout_box(elem, engine, loc, styles, region)
                })?;
                apply_shift(&engine.world, &mut frame, styles);
                collector.push_item(Item::Frame(frame));
            }
        } else if let Some(elem) = child.to_packed::<TagElem>() {
            collector.push_item(Item::Tag(&elem.tag));
        } else {
            // Non-paragraph inline layout should never trigger this since it
            // only won't be triggered if we see any non-inline content.
            engine.sink.warn(warning!(
                child.span(),
                "{} may not occur inside of a paragraph and was ignored",
                child.func().name(),
            ));
        };

        if !pushed_spans {
            let len = collector.full.len() - prev_len;
            collector.spans.push(len, child.span());
        }
    }

    Ok((collector.full, collector.segments, collector.spans, collector.linebreaks))
}

/// Collects segments.
struct Collector<'a> {
    full: String,
    segments: Vec<Segment<'a>>,
    spans: SpanMapper,
    linebreaks: Vec<CollectedLinebreak<'a>>,
}

impl<'a> Collector<'a> {
    fn new(capacity: usize) -> Self {
        Self {
            full: String::new(),
            segments: Vec::with_capacity(capacity),
            spans: SpanMapper::new(),
            linebreaks: Vec::new(),
        }
    }

    fn push_text(&mut self, text: &str, styles: StyleChain<'a>) {
        self.build_text(styles, |full| full.push_str(text));
    }

    fn build_text<F>(&mut self, styles: StyleChain<'a>, f: F)
    where
        F: FnOnce(&mut String),
    {
        let prev = self.full.len();
        f(&mut self.full);
        let segment_len = self.full.len() - prev;

        // Merge adjacent text segments with the same styles.
        if let Some(Segment::Text(last_len, last_styles)) = self.segments.last_mut()
            && *last_styles == styles
        {
            *last_len += segment_len;
            return;
        }

        self.segments.push(Segment::Text(segment_len, styles));
    }

    fn push_item(&mut self, item: Item<'a>) {
        match (self.segments.last_mut(), &item) {
            // Merge adjacent weak spacing by taking the maximum.
            (
                Some(Segment::Item(Item::Absolute(prev_amount, true))),
                Item::Absolute(amount, true),
            ) => {
                *prev_amount = (*prev_amount).max(*amount);
            }

            _ => {
                self.full.push_str(item.textual());
                self.segments.push(Segment::Item(item));
            }
        }
    }
}

/// Maps byte offsets back to spans.
///
/// Stores cumulative exclusive end byte offsets in `entries: Vec<(usize, Span)>`
/// (16 bytes per entry on 64-bit targets) for O(log m) binary-search lookups,
/// and keeps atomic smart-quote entry indices in a separate `atomic_entries`
/// vector that remains unallocated when [`Feature::EditorMetadata`] is disabled.
#[derive(Default)]
pub struct SpanMapper {
    entries: Vec<(usize, Span)>,
    atomic_entries: Vec<usize>,
}

impl SpanMapper {
    /// Create a new span mapper.
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a span for a segment with the given length.
    pub fn push(&mut self, len: usize, span: Span) {
        let end = self.entries.last().map_or(0, |&(prev_end, _)| prev_end) + len;
        self.entries.push((end, span));
    }

    /// Push an atomic span segment (such as an expanded smart quote) whose
    /// shaped glyphs represent one indivisible source token.
    pub fn push_atomic(&mut self, len: usize, span: Span) {
        let entry_idx = self.entries.len();
        self.push(len, span);
        self.atomic_entries.push(entry_idx);
    }

    /// Whether any atomic span segments have been recorded.
    pub fn has_atomic_entries(&self) -> bool {
        !self.atomic_entries.is_empty()
    }

    fn is_entry_atomic(&self, entry_idx: usize) -> bool {
        !self.atomic_entries.is_empty()
            && self.atomic_entries.binary_search(&entry_idx).is_ok()
    }

    fn entry_start(&self, entry_idx: usize) -> usize {
        entry_idx.checked_sub(1).map_or(0, |prev| self.entries[prev].0)
    }

    /// Determine the span at the given byte offset.
    ///
    /// May return a detached span.
    pub fn span_at(&self, offset: usize) -> (Span, u16) {
        let idx = self.entries.partition_point(|&(end, _)| end <= offset);
        if let Some(&(_, span)) = self.entries.get(idx) {
            let start = self.entry_start(idx);
            return (span, u16::try_from(offset - start).unwrap_or(0));
        }
        (Span::detached(), 0)
    }

    /// Determine `(entry_index, (span, sub_offset), is_atomic)` at the given
    /// byte offset.
    pub fn span_entry_at(&self, offset: usize) -> (usize, (Span, u16), bool) {
        let idx = self.entries.partition_point(|&(end, _)| end <= offset);
        if let Some(&(_, span)) = self.entries.get(idx) {
            let start = self.entry_start(idx);
            return (
                idx,
                (span, u16::try_from(offset - start).unwrap_or(0)),
                self.is_entry_atomic(idx),
            );
        }
        (usize::MAX, (Span::detached(), 0), false)
    }

    /// Collect all non-detached [`ClusterSpan`] pieces overlapping `range`,
    /// with piece ranges expressed relative to `range.start`.
    pub fn spans_in(&self, range: Range, span_offset: usize) -> EcoVec<ClusterSpan> {
        self.spans_in_with_atomic_bounds(range, span_offset).0
    }

    /// Collect all non-detached [`ClusterSpan`] pieces overlapping `range`
    /// along with the union byte span in `full_text` of any overlapping atomic
    /// segments (e.g. expanded smart quotes that may split across BiDi runs).
    pub fn spans_in_with_atomic_bounds(
        &self,
        range: Range,
        span_offset: usize,
    ) -> (EcoVec<ClusterSpan>, Option<Range>) {
        let mut out = EcoVec::new();
        let mut atomic_bounds: Option<Range> = None;
        if range.is_empty() {
            return (out, atomic_bounds);
        }
        let offset_u16: u16 = span_offset.saturating_as();
        let mut idx = self.entries.partition_point(|&(end, _)| end <= range.start);
        while let Some(&(entry_end, span)) = self.entries.get(idx) {
            let entry_start = self.entry_start(idx);
            if entry_start >= range.end {
                break;
            }
            if entry_end > entry_start && !span.is_detached() {
                let is_atomic = self.is_entry_atomic(idx);
                if is_atomic {
                    atomic_bounds = Some(match atomic_bounds {
                        Some(prev) => {
                            prev.start.min(entry_start)..prev.end.max(entry_end)
                        }
                        None => entry_start..entry_end,
                    });
                }
                let overlap_start = range.start.max(entry_start);
                let overlap_end = range.end.min(entry_end);
                let sub = u16::try_from(overlap_start - entry_start)
                    .unwrap_or(0)
                    .saturating_add(offset_u16);
                out.push(ClusterSpan {
                    range: (overlap_start - range.start)..(overlap_end - range.start),
                    span: (span, sub),
                    is_atomic,
                });
            }
            idx += 1;
        }
        (out, atomic_bounds)
    }
}
