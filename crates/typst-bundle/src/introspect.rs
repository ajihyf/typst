use std::fmt::{self, Debug, Formatter};
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::sync::Arc;

use ecow::{EcoString, EcoVec};
use rustc_hash::{FxHashMap, FxHashSet};
use typst_html::HtmlIntrospector;
use typst_layout::PagedIntrospector;
use typst_library::diag::StrResult;
use typst_library::foundations::{Content, Label, Selector};
use typst_library::introspection::{
    CounterQueryUpdates, DocumentPosition, ElementIntrospector,
    ElementIntrospectorBuilder, Introspector, Location,
};
use typst_library::model::{AssetElem, DocumentElem, LinkElem, Numbering};
use typst_syntax::VirtualPath;

use crate::{BundleDocument, Item};

/// An introspector implementation for bundles.
#[derive(Clone)]
pub struct BundleIntrospector {
    /// The paths of and introspectors for all bundle documents. Does not
    /// include assets.
    children: Vec<(VirtualPath, ChildIntrospector, Location)>,
    /// The underlying target-agnostic introspector used for most queries.
    /// The positions are off-by-one indices into `children`.
    elements: ElementIntrospector<Option<NonZeroUsize>>,
    /// Maps from element locations to assigned link anchors. This is used to
    /// support intra-doc links. Link anchors are local to the relevant
    /// document.
    anchors: FxHashMap<Location, EcoString>,
}

impl BundleIntrospector {
    /// Creates an introspector for a bundle.
    #[typst_macros::time(name = "introspect bundle")]
    pub(crate) fn new(items: &[Item]) -> BundleIntrospector {
        let mut builder = BundleIntrospectorBuilder::default();
        for item in items {
            builder.discover_item(item);
        }
        builder.finish()
    }

    /// Computes all locations that are referenced by intra-doc links of any
    /// kind and returns them organized by the document they are in.
    pub fn link_targets(&self) -> FxHashMap<&VirtualPath, FxHashSet<Location>> {
        let mut map: FxHashMap<&VirtualPath, FxHashSet<Location>> = FxHashMap::default();
        for target in LinkElem::find_destinations(self).chain(
            self.children
                .iter()
                .flat_map(|(_, child, _)| child.frame_link_targets())
                .copied(),
        ) {
            let Some(path) = self.path(target) else { continue };
            map.entry(path).or_default().insert(target);
        }
        map
    }

    /// Enriches an existing introspector with HTML link anchors, which were
    /// assigned to the DOM in a post-processing step.
    pub fn set_anchors(&mut self, anchors: FxHashMap<Location, EcoString>) {
        self.anchors = anchors;
    }

    /// Retrieves the child introspector for the given location.
    ///
    /// Returns `None` if the location is not within a document.
    fn child(&self, location: Location) -> Option<&ChildIntrospector> {
        let pos = *self.elements.position(location)?;
        let index = pos?.get() - 1;
        Some(&self.children[index].1)
    }
}

impl Introspector for BundleIntrospector {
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

    fn query_counter_updates(
        &self,
        selector: &Selector,
        include_page: bool,
    ) -> CounterQueryUpdates {
        if include_page {
            self.elements
                .query_counter_updates_with_page(selector, |loc| self.page(loc))
        } else {
            self.elements.query_counter_updates(selector)
        }
    }

    fn label_count(&self, label: Label) -> usize {
        self.elements.label_count(label)
    }

    fn locator(&self, key: u128, base: Location) -> Option<Location> {
        self.elements.locator(key, base)
    }

    fn pages(&self, location: Location) -> Option<NonZeroUsize> {
        self.child(location)?.pages(location)
    }

    fn page(&self, location: Location) -> Option<NonZeroUsize> {
        self.child(location)?.page(location)
    }

    fn position(&self, location: Location) -> Option<DocumentPosition> {
        self.child(location)?.position(location)
    }

    fn page_numbering(&self, location: Location) -> Option<&Numbering> {
        self.child(location)?.page_numbering(location)
    }

    fn page_supplement(&self, location: Location) -> Option<&Content> {
        self.child(location)?.page_supplement(location)
    }

    fn anchor(&self, location: Location) -> Option<&EcoString> {
        self.anchors.get(&location)
    }

    fn document(&self, location: Location) -> Option<Location> {
        let index = *self.elements.position(location)?;
        if let Some(index) = index {
            return Some(self.children[index.get() - 1].2);
        }

        self.elements
            .get_by_loc(&location)?
            .to_packed::<DocumentElem>()
            .map(|doc| doc.location().unwrap())
    }

    fn path(&self, location: Location) -> Option<&VirtualPath> {
        // Check whether the location is that of an element within one of the
        // bundle documents.
        let index = *self.elements.position(location)?;
        if let Some(index) = index {
            return Some(&self.children[index.get() - 1].0);
        }

        // Check whether the location is that of a document or asset itself.
        let content = self.elements.get_by_loc(&location)?;
        if let Some(doc) = content.to_packed::<DocumentElem>() {
            Some(doc.path.as_ref())
        } else if let Some(asset) = content.to_packed::<AssetElem>() {
            Some(asset.path.as_ref())
        } else {
            None
        }
    }
}

impl Debug for BundleIntrospector {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.pad("BundleIntrospector(..)")
    }
}

/// An introspector for a bundle document.
#[derive(Clone)]
enum ChildIntrospector {
    Paged(Arc<PagedIntrospector>),
    Html(Arc<HtmlIntrospector>),
}

impl ChildIntrospector {
    /// Returns the locations that the underlying document links to via
    /// `FrameItem::Link`.
    pub fn frame_link_targets(&self) -> &FxHashSet<Location> {
        match self {
            Self::Paged(introspector) => introspector.frame_link_targets(),
            Self::Html(introspector) => introspector.frame_link_targets(),
        }
    }
}

impl Deref for ChildIntrospector {
    type Target = dyn Introspector;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Paged(introspector) => introspector.as_ref(),
            Self::Html(introspector) => introspector.as_ref(),
        }
    }
}

/// An introspector implementation for HTML documents.
#[derive(Default)]
struct BundleIntrospectorBuilder {
    subdocuments: Vec<(VirtualPath, ChildIntrospector, Location)>,
    elements: ElementIntrospectorBuilder<Option<NonZeroUsize>>,
}

impl BundleIntrospectorBuilder {
    /// Returns the resulting introspector.
    fn finish(self) -> BundleIntrospector {
        BundleIntrospector {
            children: self.subdocuments,
            elements: self.elements.finalize(),
            anchors: FxHashMap::default(),
        }
    }

    /// Discovers introspectibles in a bundle item.
    fn discover_item(&mut self, item: &Item) {
        match item {
            Item::Tag(tag) => self.elements.discover_tag(tag, None),
            Item::Asset(..) => {}
            Item::Document(path, doc, loc) => self.discover_document(path, doc, *loc),
        }
    }

    /// Discovers introspectibles in a bundle document.
    fn discover_document(
        &mut self,
        path: &VirtualPath,
        doc: &BundleDocument,
        loc: Location,
    ) {
        let pos = NonZeroUsize::new(1 + self.subdocuments.len());
        let subintrospector = match doc {
            BundleDocument::Paged(doc, _) => {
                self.elements
                    .discover_elements(doc.introspector().elements(), |_| pos);
                ChildIntrospector::Paged(doc.introspector().clone())
            }
            BundleDocument::Html(doc) => {
                self.elements
                    .discover_elements(doc.introspector().elements(), |_| pos);
                ChildIntrospector::Html(doc.introspector().clone())
            }
        };
        self.subdocuments.push((path.clone(), subintrospector, loc));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use typst_layout::{Page, PagedDocument};
    use typst_library::foundations::NativeElement;
    use typst_library::introspection::{
        Counter, CounterKey, CounterState, CounterUpdate, Tag, TagFlags,
    };
    use typst_library::layout::{Frame, FrameItem, Point, Size};
    use typst_library::model::{DocumentInfo, FootnoteElem};
    use typst_syntax::Span;
    use typst_utils::NonZeroExt;

    fn make_page_with_elems(elems: Vec<(Location, Content)>) -> Page {
        let mut frame = Frame::hard(Size::zero());
        for (loc, mut elem) in elems {
            elem.set_location(loc);
            let flags = TagFlags { introspectable: true, tagged: false };
            frame.push(Point::zero(), FrameItem::Tag(Tag::Start(elem, flags)));
            frame.push(Point::zero(), FrameItem::Tag(Tag::End(loc, loc.hash(), flags)));
        }
        Page {
            frame,
            bleed: typst_library::layout::Sides::splat(typst_library::layout::Abs::zero()),
            fill: typst_library::foundations::Smart::Auto,
            numbering: None,
            supplement: Content::empty(),
            number: 1,
        }
    }

    #[test]
    fn bundle_introspector_projects_counter_updates_and_isolates_subdocument_pages() {
        use comemo::Track;
        use typst_library::foundations::BundlePath;
        use typst_library::model::DocumentElem;

        let make_doc_items =
            |doc_loc: Location, path: &str, pages: Vec<Page>| -> Vec<Item> {
                let vpath = VirtualPath::new(path).unwrap();
                let mut doc_elem = DocumentElem::new(
                    BundlePath::new(vpath.clone()).unwrap(),
                    Content::empty(),
                )
                .pack();
                doc_elem.set_location(doc_loc);
                let flags = TagFlags { introspectable: true, tagged: false };
                let doc = PagedDocument::new(pages.into(), DocumentInfo::default());
                vec![
                    Item::Tag(Tag::Start(doc_elem, flags)),
                    Item::Document(
                        vpath,
                        BundleDocument::Paged(
                            Box::new(doc),
                            crate::PagedExtras {
                                format: crate::PagedFormat::Pdf,
                                anchors: Vec::new(),
                            },
                        ),
                        doc_loc,
                    ),
                    Item::Tag(Tag::End(doc_loc, doc_loc.hash(), flags)),
                ]
            };

        let mut doc2_page_state = CounterState::init(true);
        doc2_page_state.step(NonZeroUsize::ONE, 6);

        let make_bundle = |fn_text: &str| {
            let fn_elem = FootnoteElem::with_content(
                typst_library::text::TextElem::packed(fn_text),
            )
            .pack();
            let page_update_doc1 = Counter::new(CounterKey::Page)
                .update(Span::detached(), CounterUpdate::Set(CounterState::init(true)));
            let page_update_doc2 = Counter::new(CounterKey::Page)
                .update(Span::detached(), CounterUpdate::Set(doc2_page_state.clone()));

            // doc1: footnote on page 1, page counter update (set 1) on page 2.
            let mut items = make_doc_items(
                Location::new(1),
                "doc1.pdf",
                vec![
                    make_page_with_elems(vec![(Location::new(10), fn_elem)]),
                    make_page_with_elems(vec![(Location::new(20), page_update_doc1)]),
                ],
            );
            // doc2: empty pages 1-2, page counter update (set 7) on page 3.
            items.extend(make_doc_items(
                Location::new(2),
                "doc2.pdf",
                vec![
                    make_page_with_elems(Vec::new()),
                    make_page_with_elems(Vec::new()),
                    make_page_with_elems(vec![(Location::new(30), page_update_doc2)]),
                ],
            ));
            BundleIntrospector::new(&items)
        };

        let bi1 = make_bundle("Footnote body A");
        let bi2 = make_bundle("Footnote body B");

        let fn_sel = FootnoteElem::ELEM.select();
        let fn_u1 = bi1.query_counter_updates(&fn_sel, false);
        let fn_u2 = bi2.query_counter_updates(&fn_sel, false);
        assert_eq!(fn_u1.len(), 1);
        assert_eq!(fn_u1[0].update, Some(CounterUpdate::Step(NonZeroUsize::ONE)));
        assert_eq!(fn_u1[0].page, None);
        assert_eq!(*fn_u1, *fn_u2);
        assert_eq!(typst_utils::hash128(&fn_u1), typst_utils::hash128(&fn_u2));

        // Verify `Counter::select` produces `Selector::Within` per subdocument
        // and `query_counter_updates(..., true)` isolates each subdocument's
        // updates and physical page numbers.
        let tracked = (&bi1 as &dyn Introspector).track();
        let doc1_page_sel =
            Counter::new(CounterKey::Page).select(tracked, Location::new(10));
        let doc2_page_sel =
            Counter::new(CounterKey::Page).select(tracked, Location::new(30));

        let doc1_u = bi1.query_counter_updates(&doc1_page_sel, true);
        assert_eq!(doc1_u.len(), 1);
        assert_eq!(doc1_u[0].page, NonZeroUsize::new(2));
        assert_eq!(doc1_u[0].update, Some(CounterUpdate::Set(CounterState::init(true))));

        let doc2_u = bi1.query_counter_updates(&doc2_page_sel, true);
        assert_eq!(doc2_u.len(), 1);
        assert_eq!(doc2_u[0].page, NonZeroUsize::new(3));
        assert_eq!(doc2_u[0].update, Some(CounterUpdate::Set(doc2_page_state)));
    }
}
