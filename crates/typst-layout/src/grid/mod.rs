mod layouter;
mod lines;
mod repeated;
mod rowspans;

pub use self::layouter::GridLayouter;

use typst_library::diag::SourceResult;
use typst_library::engine::Engine;
use typst_library::foundations::{Content, NativeElement, Packed, StyleChain};
use typst_library::introspection::{Location, Locator, SplitLocator, Tag, TagFlags};
use typst_library::layout::grid::resolve::Cell;
use typst_library::layout::{
    Fragment, Frame, FrameItem, FrameParent, GridCell, GridCellKind, GridCellMetadata,
    GridElem, GroupItem, Inherit, Point, Regions, Size,
};
use typst_library::model::{TableCell, TableElem};

use self::layouter::RowPiece;
use self::lines::{
    LineSegment, generate_line_segments, hline_stroke_at_column, vline_stroke_at_row,
};
use self::rowspans::{Rowspan, UnbreakableRowGroup};

#[derive(Debug, Clone, Copy)]
pub(super) struct CellTagMeta {
    pub(super) kind: GridCellKind,
    pub(super) location: Location,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) colspan: usize,
    pub(super) rowspan: usize,
    pub(super) is_repeated: bool,
}

impl CellTagMeta {
    pub(super) fn into_metadata(
        self,
        size: Size,
        slice_index: usize,
    ) -> GridCellMetadata {
        GridCellMetadata {
            kind: self.kind,
            location: Some(self.location),
            size,
            x: self.x,
            y: self.y,
            colspan: self.colspan,
            rowspan: self.rowspan,
            is_repeated: self.is_repeated,
            slice_index,
        }
    }
}

/// Attach [`GridCellMetadata`] to a laid-out cell frame without mutating any
/// hard frame's coordinate system or clobbering existing frame metadata.
pub(super) fn attach_grid_cell_meta(frame: &mut Frame, meta: GridCellMetadata) {
    if frame.kind().is_soft()
        && frame.content_hint() == '\0'
        && frame.line_meta().is_none()
        && frame.grid_cell_meta().is_none()
    {
        frame.set_grid_cell_meta(meta);
    } else {
        let mut wrapper = Frame::soft(meta.size);
        if frame.has_baseline() {
            wrapper.set_baseline(frame.baseline());
        }
        wrapper
            .push(Point::zero(), FrameItem::Group(GroupItem::new(std::mem::take(frame))));
        wrapper.set_grid_cell_meta(meta);
        *frame = wrapper;
    }
}

/// Layout the cell into the given regions.
///
/// The `disambiguator` indicates which instance of this cell this should be
/// layouted as. For normal cells, it is always `0`, but for headers and
/// footers, it indicates the index of the header/footer among all. See the
/// [`Locator`] docs for more details on the concepts behind this.
pub fn layout_cell(
    cell: &Cell,
    engine: &mut Engine,
    locator: Locator,
    styles: StyleChain,
    regions: Regions,
    is_repeated: bool,
) -> SourceResult<Fragment> {
    layout_cell_with_meta(cell, engine, locator, styles, regions, is_repeated)
        .map(|(fragment, _)| fragment)
}

/// Layout the cell into the given regions, also returning its resolved tag
/// metadata for [`GridCellMetadata`] emission.
pub(super) fn layout_cell_with_meta(
    cell: &Cell,
    engine: &mut Engine,
    locator: Locator,
    styles: StyleChain,
    regions: Regions,
    is_repeated: bool,
) -> SourceResult<(Fragment, Option<CellTagMeta>)> {
    // HACK: manually generate tags for table and grid cells. Ideally table and
    // grid cells could just be marked as locatable, but the tags are somehow
    // considered significant for layouting. This hack together with a check in
    // the grid layouter makes the test suite pass.
    let mut locator = locator.split();
    let mut tags = None;
    let mut cell_meta = None;
    let default_styles = StyleChain::default();
    if let Some(table_cell) = cell.body.to_packed::<TableCell>() {
        let mut table_cell = table_cell.clone();
        table_cell.is_repeated.set(is_repeated);
        let x = table_cell.x.get(default_styles).custom().unwrap_or(0);
        let y = table_cell.y.get(default_styles).custom().unwrap_or(0);
        let (elem, loc, key) = generate_tags(table_cell, &mut locator, engine);
        cell_meta = Some(CellTagMeta {
            kind: GridCellKind::Table,
            location: loc,
            x,
            y,
            colspan: cell.colspan.get(),
            rowspan: cell.rowspan.get(),
            is_repeated,
        });
        tags = Some((elem, loc, key));
    } else if let Some(grid_cell) = cell.body.to_packed::<GridCell>() {
        let mut grid_cell = grid_cell.clone();
        grid_cell.is_repeated.set(is_repeated);
        let x = grid_cell.x.get(default_styles).custom().unwrap_or(0);
        let y = grid_cell.y.get(default_styles).custom().unwrap_or(0);
        let (elem, loc, key) = generate_tags(grid_cell, &mut locator, engine);
        cell_meta = Some(CellTagMeta {
            kind: GridCellKind::Grid,
            location: loc,
            x,
            y,
            colspan: cell.colspan.get(),
            rowspan: cell.rowspan.get(),
            is_repeated,
        });
        tags = Some((elem, loc, key));
    }

    let locator = locator.next(&cell.body.span());
    let fragment = crate::layout_fragment(engine, &cell.body, locator, styles, regions)?;

    // Manually insert tags.
    let mut frames = fragment.into_frames();
    if let Some((elem, loc, key)) = tags
        && let Some((first, remainder)) = frames.split_first_mut()
    {
        let flags = TagFlags { introspectable: true, tagged: true };
        if remainder.is_empty() {
            first.prepend(Point::zero(), FrameItem::Tag(Tag::Start(elem, flags)));
            first.push(Point::zero(), FrameItem::Tag(Tag::End(loc, key, flags)));
        } else {
            // If there is more than one frame, set the logical parent of all
            // frames to the cell, which converts them to group frames. Then
            // prepend the start and end tags containing no content. The first
            // frame is also a logical child to guarantee correct ordering
            // in the introspector, since logical children are currently
            // inserted immediately after the start tag of the parent element
            // preceding any content within the parent element's tags.
            for frame in frames.iter_mut() {
                frame.set_parent(FrameParent::new(loc, Inherit::Yes));
            }
            frames.first_mut().unwrap().prepend_multiple([
                (Point::zero(), FrameItem::Tag(Tag::Start(elem, flags))),
                (Point::zero(), FrameItem::Tag(Tag::End(loc, key, flags))),
            ]);
        }
    }

    Ok((Fragment::frames(frames), cell_meta))
}

fn generate_tags<T: NativeElement>(
    mut cell: Packed<T>,
    locator: &mut SplitLocator,
    engine: &mut Engine,
) -> (Content, Location, u128) {
    let key = typst_utils::hash128(&cell);
    let loc = locator.next_location(engine, key, cell.span());
    cell.set_location(loc);
    (cell.pack(), loc, key)
}

/// Layout the grid.
#[typst_macros::time(span = elem.span())]
pub fn layout_grid(
    elem: &Packed<GridElem>,
    engine: &mut Engine,
    locator: Locator,
    styles: StyleChain,
    regions: Regions,
) -> SourceResult<Fragment> {
    let grid = elem.grid.as_ref().unwrap();
    GridLayouter::new(grid, regions, locator, styles, elem.span()).layout(engine)
}

/// Layout the table.
#[typst_macros::time(span = elem.span())]
pub fn layout_table(
    elem: &Packed<TableElem>,
    engine: &mut Engine,
    locator: Locator,
    styles: StyleChain,
    regions: Regions,
) -> SourceResult<Fragment> {
    let grid = elem.grid.as_ref().unwrap();
    GridLayouter::new(grid, regions, locator, styles, elem.span()).layout(engine)
}
