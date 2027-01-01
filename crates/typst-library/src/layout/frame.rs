//! Finished documents.

use std::fmt::{self, Debug, Formatter};
use std::ops::Range;
use std::sync::Arc;

use ecow::{EcoString, EcoVec};
use typst_syntax::Span;
use typst_utils::{LazyHash, Numeric};

use crate::foundations::Label;
use crate::introspection::{CounterUpdateElem, Location, Tag};
use crate::layout::{Abs, Axes, Dir, FixedAlignment, Point, Size, Transform};
use crate::model::Destination;
use crate::text::TextItem;
use crate::visualize::{Color, Curve, FixedStroke, Geometry, Image, Paint, Shape};

/// A finished layout with items at fixed positions.
#[derive(Default, Clone, Hash)]
pub struct Frame {
    /// The size of the frame.
    size: Size,
    /// The baseline of the frame measured from the top. If this is `None`, the
    /// frame's implicit baseline is at the bottom.
    baseline: Option<Abs>,
    /// The items composing this layout.
    items: Arc<LazyHash<Vec<(Point, FrameItem)>>>,
    /// The eaten character for content hints.
    content_hint: char,
    /// The hardness of this frame.
    ///
    /// Determines whether it is a boundary for gradient drawing.
    kind: FrameKind,
    /// Summary of this frame and its descendants. Fits in the byte used by
    /// the editor metadata hint, including when editor metadata is disabled.
    flags: FrameFlags,
    /// Optional non-visual layout metadata emitted when
    /// [`Feature::EditorMetadata`](crate::Feature::EditorMetadata) is enabled.
    editor_meta: Option<Arc<FrameEditorMeta>>,
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Default, Hash)]
    struct FrameFlags: u8 {
        const EDITOR_META = 1;
        const TAGS_OR_LINKS = 2;
        const COUNTER_UPDATE = 4;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum FrameEditorMeta {
    Line(LineMetadata),
    TableCell(TableCellMetadata),
    TextRun(TextRunMetadata),
    FlowArea(FlowAreaMetadata),
}

/// The semantic kind of a flat top-level flow area on a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlowAreaKind {
    /// A single-column root page body flow.
    PageBody,
    /// One column of a multi-column flow (`page(columns: N)` or `columns(N)`).
    Column,
    /// A floating placement (`place(float: true, ...)`).
    Float,
    /// The footnote area (separator + footnote entries) at the bottom of a
    /// column or page.
    FootnoteArea,
}

/// Non-visual metadata describing a flat top-level flow area, attached to the
/// flow area's [`Frame`] when
/// [`Feature::EditorMetadata`](crate::Feature::EditorMetadata) is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlowAreaMetadata {
    /// The kind of flow area (`PageBody`, `Column`, `Float`, or `FootnoteArea`).
    pub kind: FlowAreaKind,
    /// Zero-based logical column index (`0` for non-column areas or the first
    /// column).
    pub column_index: usize,
    /// Total number of columns in the enclosing multi-column container (`1` for
    /// non-column or parent-scoped areas).
    pub column_count: usize,
    /// Zero-based region or slice index within the flow or insertion area.
    pub slice_index: usize,
}

/// Non-visual metadata describing a laid-out table cell slice, attached to the
/// cell's [`Frame`] when
/// [`Feature::EditorMetadata`](crate::Feature::EditorMetadata) is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TableCellMetadata {
    /// The introspectable location of the [`TableCell`](crate::model::TableCell)
    /// element, shared across all cross-region slices of the same cell
    /// placement.
    pub location: Option<Location>,
    /// The exact laid-out slot size of this cell slice in the table, spanning
    /// its resolved column width (`colspan`) and resolved row height(s) in
    /// this region.
    pub size: Size,
    /// Logical column index of the cell's origin in the resolved table (without
    /// gutter tracks).
    pub x: usize,
    /// Logical row index of the cell's origin in the resolved table (without
    /// gutter tracks).
    pub y: usize,
    /// Logical column span of the cell.
    pub colspan: usize,
    /// Logical row span of the cell.
    pub rowspan: usize,
    /// Whether this cell placement belongs to a repeated header or footer.
    pub is_repeated: bool,
    /// Zero-based region slice index of this cell (`0` for its first region;
    /// `>= 1` for continuation slices across region breaks).
    pub slice_index: usize,
}

/// Non-visual metadata describing the unsplit shaped clusters of a laid-out
/// text run, attached to the run's [`Frame`] when
/// [`Feature::EditorMetadata`](crate::Feature::EditorMetadata) is enabled.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TextRunMetadata {
    /// True BiDi shaping direction of the run (`Dir::LTR` or `Dir::RTL`).
    pub dir: Dir,
    /// Visual left-to-right shaped clusters coalesced before `TextItem`
    /// `(font, y_offset, size)` splitting or synthetic-italic wrapping.
    pub clusters: Vec<ShapedCluster>,
}

/// A contiguous sub-slice of a [`ShapedCluster`]'s text originating from one
/// source span entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClusterSpan {
    /// Byte range within [`ShapedCluster::text`].
    pub range: Range<usize>,
    /// Source span and byte sub-offset of this piece's first byte.
    pub span: (Span, u16),
    /// Whether this piece came from an atomic source token (such as an
    /// expanded smart quote).
    pub is_atomic: bool,
}

/// A single unsplit shaped cluster within a [`TextRunMetadata`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShapedCluster {
    /// Source span and byte sub-offset of the cluster's first non-detached byte
    /// in the collected inline text.
    pub span: (Span, u16),
    /// All non-detached source span pieces overlapping [`Self::text`], in
    /// logical byte order. Covers cross-span ligatures, escaped character
    /// sequences, and cross-style graphemes.
    pub spans: EcoVec<ClusterSpan>,
    /// Original UTF-8 text slice covered by this cluster.
    pub text: EcoString,
    /// Horizontal start of the cluster's advance cell relative to the frame's
    /// left edge (excluding glyph-level `x_offset` / `justification_left` ink
    /// shifts; prior to any `Frame::translate*` or cross-run coalescing,
    /// clusters tile `[0, frame.width()]` without gaps or overlaps).
    pub x: Abs,
    /// Baseline Y coordinate of the cluster relative to the frame's top edge.
    pub baseline: Abs,
    /// Summed horizontal advance width of all glyphs in this cluster (after
    /// tracking, spacing, punctuation adjustment, and justification).
    pub width: Abs,
    /// Typographic ascent of the cluster's anchor font above `baseline`.
    pub ascent: Abs,
    /// Typographic descent of the cluster's anchor font below `baseline`.
    pub descent: Abs,
    /// Effective font size of the cluster's anchor glyph.
    pub font_size: Abs,
    /// Whether this cluster is a layout-only synthetic glyph (such as an
    /// automatic discretionary hyphen or a repeated line-start hard hyphen)
    /// with no corresponding source character in the paragraph text.
    pub is_synthetic: bool,
}

/// Non-visual metadata describing a laid-out visual line, attached to the
/// line's [`Frame`] when [`Feature::EditorMetadata`](crate::Feature::EditorMetadata)
/// is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineMetadata {
    /// Typographic ascent above the line's baseline (resolved from font
    /// `ascender` metrics of core text runs, falling back to shifted text or
    /// layout ascent).
    pub ascent: Abs,
    /// Typographic descent below the line's baseline (resolved from font
    /// `-descender` metrics of core text runs, falling back to shifted text or
    /// layout descent).
    pub descent: Abs,
    /// Dominant font size of the line's text.
    pub font_size: Abs,
    /// Base paragraph direction of the visual line (`Dir::LTR` or `Dir::RTL`).
    pub dir: Dir,
    /// Whether the line contains any visible non-empty content (glyphs,
    /// shapes, images, or non-empty inline frames).
    pub has_visible_content: bool,
    /// Anchor metadata for a [`LinebreakElem`](crate::text::LinebreakElem)
    /// terminating this visual line, if any.
    pub linebreak: Option<LinebreakAnchor>,
}

/// Anchor metadata for a [`LinebreakElem`](crate::text::LinebreakElem)
/// terminating a visual line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LinebreakAnchor {
    /// Source span of the `LinebreakElem`.
    pub span: Span,
    /// Horizontal caret position of the linebreak relative to the line frame's
    /// left edge.
    pub x: Abs,
    /// Resolved `text.size` in effect at the `LinebreakElem`.
    pub font_size: Abs,
    /// Typographic ascent of the font in effect at the `LinebreakElem`.
    pub ascent: Abs,
    /// Typographic descent of the font in effect at the `LinebreakElem`.
    pub descent: Abs,
}

/// Constructor, accessors and setters.
impl Frame {
    /// Create a new, empty frame.
    ///
    /// Panics if the size is not finite.
    #[track_caller]
    pub fn new(size: Size, kind: FrameKind) -> Self {
        assert!(size.is_finite());
        Self {
            size,
            baseline: None,
            items: Arc::new(LazyHash::new(vec![])),
            content_hint: '\0',
            kind,
            flags: FrameFlags::empty(),
            editor_meta: None,
        }
    }

    /// Create a new, empty soft frame.
    ///
    /// Panics if the size is not finite.
    #[track_caller]
    pub fn soft(size: Size) -> Self {
        Self::new(size, FrameKind::Soft)
    }

    /// Create a new, empty hard frame.
    ///
    /// Panics if the size is not finite.
    #[track_caller]
    pub fn hard(size: Size) -> Self {
        Self::new(size, FrameKind::Hard)
    }

    /// Sets the frame's content hint.
    pub fn set_content_hint(&mut self, hint: char) {
        self.content_hint = hint;
    }

    /// The content hint (if is not '\0').
    pub fn content_hint(&self) -> char {
        self.content_hint
    }

    /// Optional non-visual visual-line layout metadata, if retained.
    pub fn line_meta(&self) -> Option<&LineMetadata> {
        match self.editor_meta.as_deref() {
            Some(FrameEditorMeta::Line(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Attach non-visual visual-line layout metadata to this frame.
    pub fn set_line_meta(&mut self, meta: LineMetadata) {
        self.flags.insert(FrameFlags::EDITOR_META);
        self.editor_meta = Some(Arc::new(FrameEditorMeta::Line(meta)));
    }

    /// Optional non-visual table cell layout metadata, if retained.
    pub fn table_cell_meta(&self) -> Option<&TableCellMetadata> {
        match self.editor_meta.as_deref() {
            Some(FrameEditorMeta::TableCell(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Attach non-visual table cell layout metadata to this frame.
    pub fn set_table_cell_meta(&mut self, meta: TableCellMetadata) {
        self.flags.insert(FrameFlags::EDITOR_META);
        self.editor_meta = Some(Arc::new(FrameEditorMeta::TableCell(meta)));
    }

    /// Optional non-visual shaped text run metadata, if retained.
    pub fn text_run_meta(&self) -> Option<&TextRunMetadata> {
        match self.editor_meta.as_deref() {
            Some(FrameEditorMeta::TextRun(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Mutable reference to non-visual shaped text run metadata, if retained.
    pub fn text_run_meta_mut(&mut self) -> Option<&mut TextRunMetadata> {
        match self.editor_meta.as_mut() {
            Some(meta) if matches!(meta.as_ref(), FrameEditorMeta::TextRun(_)) => {
                match Arc::make_mut(meta) {
                    FrameEditorMeta::TextRun(run) => Some(run),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Attach non-visual shaped text run metadata to this frame.
    pub fn set_text_run_meta(&mut self, meta: TextRunMetadata) {
        self.flags.insert(FrameFlags::EDITOR_META);
        self.editor_meta = Some(Arc::new(FrameEditorMeta::TextRun(meta)));
    }

    /// Optional non-visual flow area layout metadata, if retained.
    pub fn flow_area_meta(&self) -> Option<&FlowAreaMetadata> {
        match self.editor_meta.as_deref() {
            Some(FrameEditorMeta::FlowArea(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Attach non-visual flow area layout metadata to this frame.
    pub fn set_flow_area_meta(&mut self, meta: FlowAreaMetadata) {
        self.flags.insert(FrameFlags::EDITOR_META);
        self.editor_meta = Some(Arc::new(FrameEditorMeta::FlowArea(meta)));
    }

    /// Whether this frame or any descendant frame carries [`FlowAreaMetadata`].
    ///
    /// Short-circuits in O(1) when [`Self::has_editor_meta`] is `false`.
    pub fn contains_flow_area_meta(&self) -> bool {
        if !self.has_editor_meta() {
            return false;
        }
        if self.flow_area_meta().is_some() {
            return true;
        }
        self.items().any(|(_, item)| {
            matches!(item, FrameItem::Group(group) if group.frame.contains_flow_area_meta())
        })
    }

    /// Recursively clear [`FlowAreaMetadata`] from this frame and its
    /// descendants without touching visual items or other editor metadata.
    ///
    /// Performs no copy-on-write cloning when no descendant carries
    /// [`FlowAreaMetadata`].
    pub fn strip_flow_area_meta(&mut self) {
        if !self.contains_flow_area_meta() {
            return;
        }
        if self.flow_area_meta().is_some() {
            self.editor_meta = None;
        }
        let has_child_flow_area = self.items().any(|(_, item)| {
            matches!(item, FrameItem::Group(group) if group.frame.contains_flow_area_meta())
        });
        if has_child_flow_area {
            for (_, item) in Arc::make_mut(&mut self.items).iter_mut() {
                if let FrameItem::Group(group) = item
                    && group.frame.contains_flow_area_meta()
                {
                    group.frame.strip_flow_area_meta();
                }
            }
        }
        let any_meta = self.editor_meta.is_some()
            || self.items().any(|(_, item)| {
                matches!(item, FrameItem::Group(group) if group.frame.has_editor_meta())
            });
        self.flags.set(FrameFlags::EDITOR_META, any_meta);
    }

    /// Whether this frame directly carries editor metadata in its own slot.
    pub fn has_direct_editor_meta(&self) -> bool {
        self.editor_meta.is_some()
    }

    /// Whether this frame or any descendant frame carries editor metadata.
    pub fn has_editor_meta(&self) -> bool {
        self.flags.contains(FrameFlags::EDITOR_META)
    }

    /// Whether the frame or any descendant has a tag or internal link.
    pub fn has_tags_or_links(&self) -> bool {
        self.flags.contains(FrameFlags::TAGS_OR_LINKS)
    }

    pub(crate) fn has_counter_updates(&self) -> bool {
        self.flags.contains(FrameFlags::COUNTER_UPDATE)
    }

    /// Sets the frame's hardness.
    pub fn set_kind(&mut self, kind: FrameKind) {
        self.kind = kind;
    }

    /// Sets the frame's hardness builder-style.
    pub fn with_kind(mut self, kind: FrameKind) -> Self {
        self.kind = kind;
        self
    }

    /// Whether the frame is hard or soft.
    pub fn kind(&self) -> FrameKind {
        self.kind
    }

    /// Whether the frame contains no items.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Whether this frame is empty of real items, ignoring soft wrappers
    /// (and clip/transform/parent wrappers around them) retained solely for
    /// [`LineMetadata`], [`TableCellMetadata`], [`TextRunMetadata`], or
    /// [`FlowAreaMetadata`].
    ///
    /// When [`Feature::EditorMetadata`](crate::Feature::EditorMetadata) is
    /// disabled, `has_editor_meta` is always `false`, so this reduces to an
    /// O(1) [`Self::is_empty`] check.
    pub fn is_content_empty(&self) -> bool {
        self.is_empty() || (self.has_editor_meta() && self.is_editor_meta_only())
    }

    fn is_editor_meta_only(&self) -> bool {
        !self.items.is_empty()
            && self.items.iter().all(|(_, item)| item.is_editor_meta_only())
    }

    /// The size of the frame.
    pub fn size(&self) -> Size {
        self.size
    }

    /// The size of the frame, mutably.
    pub fn size_mut(&mut self) -> &mut Size {
        &mut self.size
    }

    /// Set the size of the frame.
    pub fn set_size(&mut self, size: Size) {
        self.size = size;
    }

    /// The width of the frame.
    pub fn width(&self) -> Abs {
        self.size.x
    }

    /// The height of the frame.
    pub fn height(&self) -> Abs {
        self.size.y
    }

    /// The vertical position of the frame's baseline.
    pub fn baseline(&self) -> Abs {
        self.baseline.unwrap_or(self.size.y)
    }

    /// Whether the frame has a non-default baseline.
    pub fn has_baseline(&self) -> bool {
        self.baseline.is_some()
    }

    /// Set the frame's baseline from the top.
    pub fn set_baseline(&mut self, baseline: Abs) {
        self.baseline = Some(baseline);
    }

    /// Remove the frame's natural baseline. This might be needed after
    /// applying a certain transformation that would invalidate the baseline
    /// position, in such a way that the ideal new position is not clear.
    pub fn clear_baseline(&mut self) {
        self.baseline = None;
    }

    /// The distance from the baseline to the top of the frame.
    ///
    /// This is the same as `baseline()`, but more in line with the terminology
    /// used in math layout.
    pub fn ascent(&self) -> Abs {
        self.baseline()
    }

    /// The distance from the baseline to the bottom of the frame.
    pub fn descent(&self) -> Abs {
        self.size.y - self.baseline()
    }

    /// An iterator over the items inside this frame alongside their positions
    /// relative to the top-left of the frame.
    pub fn items(&self) -> std::slice::Iter<'_, (Point, FrameItem)> {
        self.items.iter()
    }
}

/// Insert items and subframes.
impl Frame {
    /// The layer the next item will be added on. This corresponds to the number
    /// of items in the frame.
    pub fn layer(&self) -> usize {
        self.items.len()
    }

    /// Add an item at a position in the foreground.
    pub fn push(&mut self, pos: Point, item: FrameItem) {
        self.flags |= item.flags();
        Arc::make_mut(&mut self.items).push((pos, item));
    }

    /// Add multiple items at a position in the foreground.
    ///
    /// The first item in the iterator will be the one that is most in the
    /// background.
    pub fn push_multiple<I>(&mut self, items: I)
    where
        I: IntoIterator<Item = (Point, FrameItem)>,
    {
        let sink = Arc::make_mut(&mut self.items);
        for (pos, item) in items {
            self.flags |= item.flags();
            sink.push((pos, item));
        }
    }

    /// Add a frame at a position in the foreground.
    ///
    /// Automatically decides whether to inline the frame or to include it as a
    /// group based on the number of items in it.
    pub fn push_frame(&mut self, pos: Point, frame: Frame) {
        if self.should_inline(&frame) {
            self.inline(self.layer(), pos, frame);
        } else {
            self.push(pos, FrameItem::Group(GroupItem::new(frame)));
        }
    }

    /// Insert an item at the given layer in the frame.
    ///
    /// This panics if the layer is greater than the number of layers present.
    #[track_caller]
    pub fn insert(&mut self, layer: usize, pos: Point, item: FrameItem) {
        self.flags |= item.flags();
        Arc::make_mut(&mut self.items).insert(layer, (pos, item));
    }

    /// Add an item at a position in the background.
    pub fn prepend(&mut self, pos: Point, item: FrameItem) {
        self.insert(0, pos, item);
    }

    /// Add multiple items at a position in the background.
    ///
    /// The first item in the iterator will be the one that is most in the
    /// background.
    pub fn prepend_multiple<I>(&mut self, items: I)
    where
        I: IntoIterator<Item = (Point, FrameItem)>,
    {
        Arc::make_mut(&mut self.items).splice(
            0..0,
            items.into_iter().inspect(|(_, item)| self.flags |= item.flags()),
        );
    }

    /// Add a frame at a position in the background.
    pub fn prepend_frame(&mut self, pos: Point, frame: Frame) {
        if self.should_inline(&frame) {
            self.inline(0, pos, frame);
        } else {
            self.prepend(pos, FrameItem::Group(GroupItem::new(frame)));
        }
    }

    /// Filters out items in the frame in-place.
    pub fn retain(&mut self, mut filter: impl FnMut(&mut FrameItem) -> bool) {
        let mut flags = FrameFlags::empty();
        flags.set(FrameFlags::EDITOR_META, self.editor_meta.is_some());
        Arc::make_mut(&mut self.items).retain_mut(|(_, item)| {
            let keep = filter(item);
            if keep {
                flags |= item.flags();
            }
            keep
        });
        self.flags = flags;
    }

    /// Whether the given frame should be inlined.
    fn should_inline(&self, frame: &Frame) -> bool {
        let c = frame.content_hint == '\0';
        // We do not inline big frames, hard frames, or frames carrying layout
        // metadata.
        c && frame.editor_meta.is_none()
            && frame.kind().is_soft()
            && (self.items.is_empty() || frame.items.len() <= 5)
    }

    /// Inline a frame at the given layer.
    fn inline(&mut self, layer: usize, pos: Point, frame: Frame) {
        // Skip work if there's nothing to do.
        if frame.items.is_empty() {
            return;
        }
        self.flags |= frame.flags;

        // Try to just reuse the items.
        if pos.is_zero() && self.items.is_empty() {
            self.items = frame.items;
            return;
        }

        // Try to transfer the items without adjusting the position.
        // Also try to reuse the items if the Arc isn't shared.
        let range = layer..layer;
        if pos.is_zero() {
            let sink = Arc::make_mut(&mut self.items);
            match Arc::try_unwrap(frame.items) {
                Ok(items) => {
                    sink.splice(range, items.into_inner());
                }
                Err(arc) => {
                    sink.splice(range, arc.iter().cloned());
                }
            }
            return;
        }

        // We have to adjust the item positions.
        // But still try to reuse the items if the Arc isn't shared.
        let sink = Arc::make_mut(&mut self.items);
        match Arc::try_unwrap(frame.items) {
            Ok(items) => {
                sink.splice(
                    range,
                    items.into_inner().into_iter().map(|(p, e)| (p + pos, e)),
                );
            }
            Err(arc) => {
                sink.splice(range, arc.iter().cloned().map(|(p, e)| (p + pos, e)));
            }
        }
    }
}

/// Modify the frame.
impl Frame {
    /// Remove all items from the frame.
    pub fn clear(&mut self) {
        if Arc::strong_count(&self.items) == 1 {
            Arc::make_mut(&mut self.items).clear();
        } else {
            self.items = Arc::new(LazyHash::new(vec![]));
        }
        self.flags = FrameFlags::empty();
        self.editor_meta = None;
    }

    /// Adjust the frame's size, translate the original content by an offset
    /// computed according to the given alignments, and return the amount of
    /// offset.
    pub fn resize(&mut self, target: Size, align: Axes<FixedAlignment>) -> Point {
        if self.size == target {
            return Point::zero();
        }
        let offset =
            align.zip_map(target - self.size, FixedAlignment::position).to_point();
        self.size = target;
        self.translate(offset);
        offset
    }

    fn translate_editor_meta(&mut self, offset: Point) {
        if let Some(meta) = &mut self.editor_meta {
            match Arc::make_mut(meta) {
                FrameEditorMeta::Line(line_meta) => {
                    if let Some(lb) = &mut line_meta.linebreak {
                        lb.x += offset.x;
                    }
                }
                FrameEditorMeta::TableCell(_) | FrameEditorMeta::FlowArea(_) => {}
                FrameEditorMeta::TextRun(run_meta) => {
                    for cluster in &mut run_meta.clusters {
                        cluster.x += offset.x;
                        cluster.baseline += offset.y;
                    }
                }
            }
        }
    }

    /// Move the baseline and contents of the frame by an offset.
    pub fn translate(&mut self, offset: Point) {
        if !offset.is_zero() {
            if let Some(baseline) = &mut self.baseline {
                *baseline += offset.y;
            }
            self.translate_editor_meta(offset);
            for (point, _) in Arc::make_mut(&mut self.items).iter_mut() {
                *point += offset;
            }
        }
    }

    /// Move the contents of the frame without changing the baseline.
    pub fn translate_visual(&mut self, offset: Point) {
        if !offset.is_zero() {
            self.translate_editor_meta(offset);
            for (point, _) in Arc::make_mut(&mut self.items).iter_mut() {
                *point += offset;
            }
        }
    }

    /// Hide all content in the frame, but keep metadata.
    pub fn hide(&mut self) {
        self.editor_meta = None;
        self.retain(|item| match item {
            FrameItem::Group(group) => {
                group.frame.hide();
                !group.frame.is_empty()
            }
            FrameItem::Tag(_) => true,
            _ => false,
        });
    }

    /// Add a background fill.
    pub fn fill(&mut self, fill: impl Into<Paint>) {
        self.prepend(
            Point::zero(),
            FrameItem::Shape(Geometry::Rect(self.size()).filled(fill), Span::detached()),
        );
    }

    /// Arbitrarily transform the contents of the frame.
    pub fn transform(&mut self, transform: Transform) {
        if !self.is_empty() {
            self.group_preserving_empty_kind(|g| g.transform = transform);
        }
    }

    /// Clip the contents of a frame to a clip curve.
    ///
    /// The clip curve can be the size of the frame in the case of a rectangular
    /// frame. In the case of a frame with rounded corner, this should be a
    /// curve that matches the frame's outline.
    pub fn clip(&mut self, clip_curve: Curve) {
        if !self.is_empty() {
            self.group_preserving_empty_kind(|g| g.clip = Some(clip_curve));
        }
    }

    /// Add a label to the frame.
    pub fn label(&mut self, label: Label) {
        self.group(|g| g.label = Some(label));
    }

    /// Set a parent for the frame. As a result, all elements in the frame
    /// become logically ordered immediately after the given location.
    pub fn set_parent(&mut self, parent: FrameParent) {
        if !self.is_empty() {
            self.group_preserving_empty_kind(|g| g.parent = Some(parent));
        }
    }

    /// Wrap the frame's contents in a group like [`Self::group`], preserving
    /// `self.kind` when the frame only contains non-visual editor metadata
    /// (`is_content_empty()`) so hard empty blocks keep `FrameKind::Hard`
    /// identically to when `Feature::EditorMetadata` is disabled.
    fn group_preserving_empty_kind<F>(&mut self, f: F)
    where
        F: FnOnce(&mut GroupItem),
    {
        let preserved_kind = self.is_content_empty().then_some(self.kind);
        self.group(f);
        if let Some(kind) = preserved_kind {
            self.kind = kind;
        }
    }

    /// Wrap the frame's contents in a group and modify that group with `f`.
    fn group<F>(&mut self, f: F)
    where
        F: FnOnce(&mut GroupItem),
    {
        let mut wrapper = Frame::soft(self.size);
        wrapper.baseline = self.baseline;
        let mut group = GroupItem::new(std::mem::take(self));
        f(&mut group);
        wrapper.push(Point::zero(), FrameItem::Group(group));
        *self = wrapper;
    }
}

/// Tools for debugging.
impl Frame {
    /// Add a full size aqua background and a red baseline for debugging.
    pub fn mark_box(mut self) -> Self {
        self.mark_box_in_place();
        self
    }

    /// Debug in place. Add a full size aqua background and a red baseline for debugging.
    pub fn mark_box_in_place(&mut self) {
        self.insert(
            0,
            Point::zero(),
            FrameItem::Shape(
                Geometry::Rect(self.size).filled(Color::TEAL.with_alpha(0.5)),
                Span::detached(),
            ),
        );
        self.insert(
            1,
            Point::with_y(self.baseline()),
            FrameItem::Shape(
                Geometry::Line(Point::with_x(self.size.x))
                    .stroked(FixedStroke::from_pair(Color::RED, Abs::pt(1.0))),
                Span::detached(),
            ),
        );
    }

    /// Add a green marker at a position for debugging.
    pub fn mark_point(&mut self, pos: Point) {
        let radius = Abs::pt(2.0);
        self.push(
            pos - Point::splat(radius),
            FrameItem::Shape(
                Geometry::Curve(Curve::ellipse(Size::splat(2.0 * radius)))
                    .filled(Color::GREEN),
                Span::detached(),
            ),
        );
    }

    /// Add a green marker line at a position for debugging.
    pub fn mark_line(&mut self, y: Abs) {
        self.push(
            Point::with_y(y),
            FrameItem::Shape(
                Geometry::Line(Point::with_x(self.size.x))
                    .stroked(FixedStroke::from_pair(Color::GREEN, Abs::pt(1.0))),
                Span::detached(),
            ),
        );
    }
}

impl Debug for Frame {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("Frame ")?;
        f.debug_list()
            .entries(self.items.iter().map(|(_, item)| item))
            .finish()
    }
}

/// The hardness of a frame.
///
/// This corresponds to whether or not the frame is considered to be the
/// innermost parent of its contents. This is used to determine the coordinate
/// reference system for gradients.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Hash)]
pub enum FrameKind {
    /// A container which follows its parent's size.
    ///
    /// Soft frames are the default since they do not impact the layout of
    /// a gradient set on one of its children.
    #[default]
    Soft,
    /// A container which uses its own size.
    ///
    /// This is used for pages, blocks, and boxes.
    Hard,
}

impl FrameKind {
    /// Returns `true` if the frame is soft.
    pub fn is_soft(self) -> bool {
        matches!(self, Self::Soft)
    }

    /// Returns `true` if the frame is hard.
    pub fn is_hard(self) -> bool {
        matches!(self, Self::Hard)
    }
}

/// The building block frames are composed of.
#[derive(Clone, Hash)]
pub enum FrameItem {
    /// A subframe with optional transformation and clipping.
    Group(GroupItem),
    /// A run of shaped text.
    Text(TextItem),
    /// A geometric shape with optional fill and stroke.
    Shape(Shape, Span),
    /// An image and its size.
    Image(Image, Size, Span),
    /// An internal or external link to a destination.
    Link(Destination, Size),
    /// An introspectable element that produced something within this frame.
    Tag(Tag),
}

impl FrameItem {
    fn flags(&self) -> FrameFlags {
        match self {
            Self::Group(group) => group.frame.flags,
            Self::Tag(Tag::Start(elem, _)) if elem.is::<CounterUpdateElem>() => {
                FrameFlags::TAGS_OR_LINKS | FrameFlags::COUNTER_UPDATE
            }
            Self::Tag(_) | Self::Link(Destination::Location(_), _) => {
                FrameFlags::TAGS_OR_LINKS
            }
            _ => FrameFlags::empty(),
        }
    }

    /// Whether this item is a wrapper group retained solely for
    /// [`Feature::EditorMetadata`](crate::Feature::EditorMetadata) with no
    /// real visual or introspectable content inside.
    pub fn is_editor_meta_only(&self) -> bool {
        match self {
            Self::Group(group)
                if group.label.is_none()
                    && group.frame.content_hint == '\0'
                    && group.frame.has_editor_meta() =>
            {
                let is_modifier_group = group.clip.is_some()
                    || !group.transform.is_identity()
                    || group.parent.is_some();
                if is_modifier_group || group.frame.kind().is_soft() {
                    (group.frame.editor_meta.is_some() && group.frame.is_empty())
                        || group.frame.is_editor_meta_only()
                } else {
                    false
                }
            }
            _ => false,
        }
    }
}

impl Debug for FrameItem {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Self::Group(group) => group.fmt(f),
            Self::Text(text) => write!(f, "{text:?}"),
            Self::Shape(shape, _) => write!(f, "{shape:?}"),
            Self::Image(image, _, _) => write!(f, "{image:?}"),
            Self::Link(dest, _) => write!(f, "Link({dest:?})"),
            Self::Tag(tag) => write!(f, "{tag:?}"),
        }
    }
}

/// A subframe with optional transformation and clipping.
#[derive(Clone, Hash)]
pub struct GroupItem {
    /// The group's frame.
    pub frame: Frame,
    /// A transformation to apply to the group.
    pub transform: Transform,
    /// A curve which should be used to clip the group.
    pub clip: Option<Curve>,
    /// The group's label.
    pub label: Option<Label>,
    /// The group's logical parent. All elements in this group are logically
    /// ordered immediately after the parent's start location. This can be
    /// thought of as inserting the elements at the end but still inside of the
    /// parent.
    pub parent: Option<FrameParent>,
}

impl GroupItem {
    /// Create a new group with default settings.
    pub fn new(frame: Frame) -> Self {
        Self {
            frame,
            transform: Transform::identity(),
            clip: None,
            label: None,
            parent: None,
        }
    }
}

impl Debug for GroupItem {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("Group ")?;
        self.frame.fmt(f)
    }
}

/// The parent of a [`GroupItem`]. The child will be logically ordered at the
/// end but still inside of the parent.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct FrameParent {
    /// The location of the parent element.
    pub location: Location,
    /// Whether the child has inherited the parent's styles.
    pub inherit: Inherit,
}

impl FrameParent {
    /// Create a new frame parent.
    pub const fn new(location: Location, inherit: Inherit) -> Self {
        Self { location, inherit }
    }
}

/// Whether the child has inherited the parent's styles.
///
/// # Inherited
///
/// The placed text will inherit the styles from its parent (the place element).
/// So `explanation` will be underlined.
///
/// ```typ
/// #underline[
///   Some text #place(float: true, bottom + right)[explanation].
/// ]
/// ```
///
/// # Not Inherited
///
/// The footnote entry won't inherit the styles from it's parent (the footnote).
/// So `explanation` won't be underlined, unless other styles apply.
///
/// ```typ
/// #underline[
///   Some text #footnote[explanation].
/// ]
/// ```
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum Inherit {
    Yes,
    No,
}
