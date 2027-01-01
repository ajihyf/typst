use std::fmt::{self, Debug, Formatter};
use std::num::NonZeroUsize;

use ecow::{EcoString, EcoVec};

use rustc_hash::FxHashSet;
use typst_library::diag::StrResult;
use typst_library::foundations::{Content, Label, Selector};
use typst_library::introspection::{
    Counter, CounterQueryUpdates, CounterState, DocumentPosition, ElementIntrospector,
    ElementIntrospectorBuilder, Introspector, Location, PagedPosition, Tag,
};
use typst_library::layout::{Frame, FrameItem, Point, Transform};
use typst_library::model::{Destination, Numbering};
use typst_syntax::VirtualPath;
use typst_utils::NonZeroExt;

use crate::Page;

/// An introspector implementation for paged documents.
#[derive(Clone)]
pub struct PagedIntrospector {
    /// The underlying target-agnostic introspector used for most queries.
    elements: ElementIntrospector<PagedPosition>,
    /// Locations that are linked to via `FrameItem::Link`.
    frame_link_targets: FxHashSet<Location>,
    /// The number of pages in the document.
    pages: NonZeroUsize,
    /// The page numberings, indexed by page number minus 1.
    page_numberings: Vec<Option<Numbering>>,
    /// The page supplements, indexed by page number minus 1.
    page_supplements: Vec<Content>,
}

impl PagedIntrospector {
    /// Creates an introspector for a paged document.
    #[typst_macros::time(name = "introspect pages")]
    pub fn new(pages: &[Page]) -> PagedIntrospector {
        let mut elements = ElementIntrospectorBuilder::new();
        let mut frame_link_targets = FxHashSet::default();
        let mut page_numberings = Vec::with_capacity(pages.len());
        let mut page_supplements = Vec::with_capacity(pages.len());

        // Discover all elements.
        for (i, page) in pages.iter().enumerate() {
            let nr = NonZeroUsize::new(1 + i).unwrap();
            page_numberings.push(page.numbering.clone());
            page_supplements.push(page.supplement.clone());
            for item in page_entries(&page.frame).iter() {
                match item {
                    Entry::Tag(tag, point) => {
                        elements
                            .discover_tag(tag, PagedPosition { page: nr, point: *point });
                    }
                    Entry::StartInsertion => elements.start_insertion(),
                    Entry::EndInsertion(parent) => elements.end_insertion(*parent),
                    Entry::Link(loc) => {
                        frame_link_targets.insert(*loc);
                    }
                }
            }
        }

        Self {
            elements: elements.finalize(),
            frame_link_targets,
            pages: NonZeroUsize::new(pages.len()).unwrap_or(NonZeroUsize::ONE),
            page_numberings,
            page_supplements,
        }
    }

    /// Resolves the position of the location in the pages.
    pub fn position(&self, location: Location) -> Option<PagedPosition> {
        self.elements.position(location).copied()
    }

    /// The underlying element introspector.
    pub fn elements(&self) -> &ElementIntrospector<PagedPosition> {
        &self.elements
    }

    /// Returns the locations that the paged document links to via
    /// `FrameItem::Link`.
    pub fn frame_link_targets(&self) -> &FxHashSet<Location> {
        &self.frame_link_targets
    }
}

impl Introspector for PagedIntrospector {
    fn query(&self, selector: &Selector) -> EcoVec<Content> {
        self.elements.query(selector)
    }

    fn query_first(&self, selector: &Selector) -> Option<Content> {
        self.elements.query_first(selector)
    }

    fn query_unique(&self, selector: &Selector) -> StrResult<Content> {
        self.elements.query_unique(selector)
    }

    fn query_label(&self, label: Label) -> StrResult<&Content> {
        self.elements.query_label(label)
    }

    fn query_labelled(&self) -> EcoVec<Content> {
        self.elements.query_labelled()
    }

    fn query_count_before(&self, selector: &Selector, end: Location) -> usize {
        self.elements.query_count_before(selector, end)
    }

    fn query_counter_at(&self, counter: &Counter, end: Location) -> Option<CounterState> {
        self.elements.query_counter_at(counter, end)
    }

    fn query_counter_updates(&self, selector: &Selector) -> CounterQueryUpdates {
        self.elements.query_counter_updates(selector)
    }

    fn label_count(&self, label: Label) -> usize {
        self.elements.label_count(label)
    }

    fn locator(&self, key: u128, base: Location) -> Option<Location> {
        self.elements.locator(key, base)
    }

    fn pages(&self, _: Location) -> Option<NonZeroUsize> {
        Some(self.pages)
    }

    fn page(&self, location: Location) -> Option<NonZeroUsize> {
        self.elements.position(location).map(|pos| pos.page)
    }

    fn position(&self, location: Location) -> Option<DocumentPosition> {
        self.elements.position(location).copied().map(DocumentPosition::Paged)
    }

    fn page_numbering(&self, location: Location) -> Option<&Numbering> {
        let page = self.page(location)?;
        self.page_numberings
            .get(page.get() - 1)
            .and_then(|slot| slot.as_ref())
    }

    fn page_supplement(&self, location: Location) -> Option<&Content> {
        let page = self.page(location)?;
        self.page_supplements.get(page.get() - 1)
    }

    fn anchor(&self, _: Location) -> Option<&EcoString> {
        None
    }

    fn document(&self, _: Location) -> Option<Location> {
        None
    }

    fn path(&self, _: Location) -> Option<&VirtualPath> {
        None
    }
}

impl Debug for PagedIntrospector {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.pad("PagedIntrospector(..)")
    }
}

/// Page-local discoveries in traversal order. A cached page may move, so the
/// absolute page number and cross-page insertion order are resolved above.
#[derive(Clone)]
enum Entry {
    Tag(Tag, Point),
    StartInsertion,
    EndInsertion(Location),
    Link(Location),
}

#[comemo::memoize]
fn page_entries(frame: &Frame) -> EcoVec<Entry> {
    let mut entries = EcoVec::new();
    discover_frame(frame, Transform::identity(), &mut entries);
    entries
}

fn discover_frame(frame: &Frame, ts: Transform, entries: &mut EcoVec<Entry>) {
    for (pos, item) in frame.items() {
        match item {
            FrameItem::Tag(tag) => {
                let (Tag::Start(_, flags) | Tag::End(_, _, flags)) = tag;
                if flags.introspectable {
                    entries.push(Entry::Tag(tag.clone(), pos.transform(ts)));
                }
            }
            FrameItem::Group(group) => {
                if !group.frame.has_tags_or_links() {
                    continue;
                }
                let ts = ts
                    .pre_concat(Transform::translate(pos.x, pos.y))
                    .pre_concat(group.transform);
                if group.parent.is_some() {
                    entries.push(Entry::StartInsertion);
                }
                discover_frame(&group.frame, ts, entries);
                if let Some(parent) = group.parent {
                    entries.push(Entry::EndInsertion(parent.location));
                }
            }
            FrameItem::Link(Destination::Location(loc), _) => {
                entries.push(Entry::Link(*loc));
            }
            FrameItem::Text(..)
            | FrameItem::Shape(..)
            | FrameItem::Image(..)
            | FrameItem::Link(..) => {}
        }
    }
}
