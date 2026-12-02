//! The compiler for the _Typst_ markup language.
//!
//! # Steps
//! - **Parsing:**
//!   The compiler first transforms a plain string into an iterator of [tokens].
//!   This token stream is [parsed] into a [syntax tree]. The tree itself is
//!   untyped, but the [AST] module provides a typed layer over it.
//! - **Evaluation:**
//!   The next step is to [evaluate] the markup. This produces a [module],
//!   consisting of a scope of values that were exported by the code and
//!   [content], a hierarchical, styled representation of what was written in
//!   the source file. The elements of the content tree are well structured and
//!   order-independent and thus much better suited for further processing than
//!   the raw markup.
//! - **Layouting:**
//!   Next, the content is [laid out] into a
//!   [`PagedDocument`](typst_layout::PagedDocument) containing one [frame] per
//!   page with items at fixed positions.
//! - **Exporting:**
//!   These frames can finally be exported into an output format (currently PDF,
//!   PNG, SVG, and HTML).
//!
//! [tokens]: typst_syntax::SyntaxKind
//! [parsed]: typst_syntax::parse
//! [syntax tree]: typst_syntax::SyntaxNode
//! [AST]: typst_syntax::ast
//! [evaluate]: typst_eval::eval
//! [module]: crate::foundations::Module
//! [content]: crate::foundations::Content
//! [laid out]: typst_layout::layout_document
//! [frame]: crate::layout::Frame

pub extern crate comemo;
pub extern crate ecow;

pub use typst_library::*;
#[doc(inline)]
pub use typst_syntax as syntax;
#[doc(inline)]
pub use typst_utils as utils;

use std::sync::LazyLock;

use arrayvec::ArrayVec;
use comemo::{Track, Tracked};
use ecow::{EcoString, EcoVec, eco_format, eco_vec};
use rustc_hash::FxHashSet;
use typst_library::diag::{
    FileError, SourceDiagnostic, SourceResult, Warned, bail, warning,
};
use typst_library::engine::{Engine, Route, Sink, Traced};
use typst_library::foundations::{
    NativeRuleMap, Output, StyleChain, Styles, Target, TargetElem, Value,
};
use typst_library::introspection::{
    EmptyIntrospector, ITER_NAMES, Introspector, MAX_ITERS,
};
use typst_library::routines::Routines;
use typst_syntax::{FileId, Span};
use typst_timing::{TimingScope, timed};
use typst_utils::Protected;

/// Compiles sources into an output.
///
/// Supported outputs are
/// - the `PagedDocument` (defined in `typst_layout`)
/// - the `HtmlDocument` (defined in `typst_html`)
///
/// Returns the compilation output alongside warnings, if any. The contained
/// result is
/// - `Ok(output)` if there were no fatal errors.
/// - `Err(errors)` if there were fatal errors.
#[typst_macros::time]
pub fn compile<T>(world: &dyn World) -> Warned<SourceResult<T>>
where
    T: Output,
{
    let mut sink = Sink::new();
    let output = compile_impl::<T>(world.track(), Traced::default().track(), &mut sink)
        .map_err(deduplicate);
    Warned { output, warnings: sink.warnings() }
}

/// Compiles sources and returns all values and styles observed at the given
/// `span` during compilation.
#[typst_macros::time]
pub fn trace<T>(world: &dyn World, span: Span) -> EcoVec<(Value, Option<Styles>)>
where
    T: Output,
{
    let mut sink = Sink::new();
    let traced = Traced::new(span);
    compile_impl::<T>(world.track(), traced.track(), &mut sink).ok();
    sink.values()
}

/// The internal implementation of `compile` with a bit lower-level interface
/// that is also used by `trace`.
fn compile_impl<T: Output>(
    world: Tracked<dyn World + '_>,
    traced: Tracked<Traced>,
    sink: &mut Sink,
) -> SourceResult<T> {
    let library = world.library();
    match T::target() {
        Target::Paged => {}
        Target::Html => warn_or_error_for_html(&library.features, sink)?,
        Target::Bundle => warn_or_error_for_bundle(&library.features, sink)?,
    }

    let base = StyleChain::new(&library.styles);
    let target = TargetElem::target.set(T::target()).wrap();
    let styles = base.chain(&target);
    let empty_introspector = EmptyIntrospector;

    // Fetch the main source file once.
    let main = world.main();
    let main = world
        .source(main)
        .map_err(|err| hint_invalid_main_file(world, err, main))?;

    // First evaluate the main source file into a module.
    let content = typst_eval::eval(
        world,
        library,
        traced,
        sink.track_mut(),
        Route::default().track(),
        &main,
    )?
    .content();

    let mut history: ArrayVec<T, { MAX_ITERS - 1 }> = ArrayVec::new();
    let mut document: T;

    // Relayout until all introspections stabilize.
    // If that doesn't happen within five attempts, we give up.
    loop {
        let _scope = TimingScope::new(ITER_NAMES[history.len()]);
        let introspector = history
            .last()
            .map(|doc| doc.introspector())
            .unwrap_or(&empty_introspector);
        let constraint = comemo::Constraint::new();

        let mut subsink = Sink::new();
        let mut engine = Engine {
            library,
            world,
            introspector: Protected::new(introspector.track_with(&constraint)),
            traced,
            sink: subsink.track_mut(),
            route: Route::default(),
        };

        document = T::create(&mut engine, &content, styles)?;

        if timed!("check stabilized", constraint.validate(document.introspector())) {
            sink.extend_from_sink(subsink);
            break;
        }

        if history.is_full() {
            let mut introspectors =
                [&empty_introspector as &dyn Introspector; MAX_ITERS + 1];
            for i in 1..MAX_ITERS {
                introspectors[i] = history[i - 1].introspector();
            }
            introspectors[MAX_ITERS] = document.introspector();

            let warnings = typst_library::introspection::analyze(
                world,
                introspectors,
                subsink.introspections(),
            );

            sink.extend_from_sink(subsink);
            for warning in warnings {
                sink.warn(warning);
            }
            break;
        }

        history.push(document);
    }

    // Promote delayed errors.
    let delayed = sink.delayed();
    if !delayed.is_empty() {
        return Err(delayed);
    }

    Ok(document)
}

/// Deduplicate diagnostics.
fn deduplicate(mut diags: EcoVec<SourceDiagnostic>) -> EcoVec<SourceDiagnostic> {
    let mut unique = FxHashSet::default();
    diags.retain(|diag| {
        let hash = typst_utils::hash128(&(&diag.span, &diag.message));
        unique.insert(hash)
    });
    diags
}

/// Adds useful hints when the main source file couldn't be read
/// and returns the final diagnostic.
fn hint_invalid_main_file(
    world: Tracked<dyn World + '_>,
    file_error: FileError,
    input: FileId,
) -> EcoVec<SourceDiagnostic> {
    let is_utf8_error = matches!(file_error, FileError::InvalidUtf8);
    let mut diagnostic =
        SourceDiagnostic::error(Span::detached(), EcoString::from(file_error));

    // Attempt to provide helpful hints for UTF-8 errors. Perhaps the user
    // mistyped the filename. For example, they could have written "file.pdf"
    // instead of "file.typ".
    if is_utf8_error {
        match input.vpath().extension() {
            // No hints if the file is already a .typ file. The file is indeed
            // just invalid.
            Some("typ") => return eco_vec![diagnostic],

            Some(ext) => {
                diagnostic.hint(eco_format!(
                    "a file with the `.{ext}` extension is not usually a Typst file",
                ));
            }

            None => {
                diagnostic
                    .hint("a file without an extension is not usually a Typst file");
            }
        };

        if world.source(input.map(|p| p.with_extension("typ")).intern()).is_ok() {
            diagnostic.hint("check if you meant to use the `.typ` extension instead");
        }
    }

    eco_vec![diagnostic]
}

/// HTML export will warn or error depending on whether the feature flag is enabled.
fn warn_or_error_for_html(features: &Features, sink: &mut Sink) -> SourceResult<()> {
    const ISSUE: &str = "https://github.com/typst/typst/issues/5512";
    if features.is_enabled(Feature::Html) {
        sink.warn(warning!(
            Span::detached(),
            "html export is under active development and incomplete";
            hint: "its behaviour may change at any time";
            hint: "do not rely on this feature for production use cases";
            hint: "see {ISSUE} for more information";
        ));
    } else {
        bail!(
            Span::detached(),
            "html export is only available when `--features html` is passed";
            hint: "html export is under active development and incomplete";
            hint: "see {ISSUE} for more information";
        );
    }
    Ok(())
}

/// Bundle export will warn or error depending on whether the feature flag is
/// enabled.
fn warn_or_error_for_bundle(features: &Features, sink: &mut Sink) -> SourceResult<()> {
    if features.is_enabled(Feature::Bundle) {
        sink.warn(warning!(
            Span::detached(),
            "bundle export is experimental";
            hint: "its behaviour may change at any time";
            hint: "do not rely on this feature for production use cases";
        ));
    } else {
        bail!(
            Span::detached(),
            "bundle export is only available when `--features bundle` is passed";
            hint: "bundle export is experimental";
        );
    }
    Ok(())
}

/// Provides ways to construct a [`Library`].
pub trait LibraryExt {
    /// Creates the default library.
    fn default() -> Library;

    /// Creates a builder for configuring a library.
    fn builder() -> LibraryBuilder;
}

impl LibraryExt for Library {
    fn default() -> Library {
        Self::builder().build()
    }

    fn builder() -> LibraryBuilder {
        LibraryBuilder::from_routines(&ROUTINES)
    }
}

/// Defines implementation of various Typst compiler routines as a table of
/// function pointers.
///
/// This is essentially dynamic linking and done to allow for crate splitting.
static ROUTINES: LazyLock<Routines> = LazyLock::new(|| Routines {
    rules: || {
        let mut rules = NativeRuleMap::new();
        typst_layout::register(&mut rules);
        typst_html::register(&mut rules);
        rules
    },
    eval_string: typst_eval::eval_string,
    eval_closure: typst_eval::eval_closure,
    realize: typst_realize::realize,
    layout_frame: typst_layout::layout_frame,
    html_module: typst_html::module,
    html_mathml_body: typst_html::html_mathml_body,
    html_span_filled: typst_html::html_span_filled,
});

#[cfg(test)]
mod emphasis_mark_tests {
    use super::*;
    use typst_html::{HtmlDocument, HtmlOptions, html};
    use typst_library::diag::FileResult;
    use typst_library::foundations::{Bytes, Datetime, Duration};
    use typst_library::text::{Font, FontBook};
    use typst_syntax::{RootedPath, Source, VirtualPath, VirtualRoot};
    use typst_utils::LazyHash;

    struct MinimalWorld {
        library: LazyHash<Library>,
        book: LazyHash<FontBook>,
        source: Source,
    }

    impl MinimalWorld {
        fn new(text: &str) -> Self {
            let features = [Feature::Html].into_iter().collect();
            let library = Library::builder().with_features(features).build();
            let id = FileId::new(RootedPath::new(
                VirtualRoot::Project,
                VirtualPath::new("main.typ").unwrap(),
            ));
            Self {
                library: LazyHash::new(library),
                book: LazyHash::new(FontBook::new()),
                source: Source::new(id, text.into()),
            }
        }
    }

    impl World for MinimalWorld {
        fn library(&self) -> &LazyHash<Library> {
            &self.library
        }
        fn book(&self) -> &LazyHash<FontBook> {
            &self.book
        }
        fn main(&self) -> FileId {
            self.source.id()
        }
        fn source(&self, id: FileId) -> FileResult<Source> {
            if id == self.source.id() {
                Ok(self.source.clone())
            } else {
                Err(FileError::NotFound(id.vpath().get_without_slash().into()))
            }
        }
        fn file(&self, id: FileId) -> FileResult<Bytes> {
            Err(FileError::NotFound(id.vpath().get_without_slash().into()))
        }
        fn font(&self, _: usize) -> Option<Font> {
            None
        }
        fn today(&self, _: Option<Duration>) -> Option<Datetime> {
            None
        }
    }

    fn compile_html(src: &str) -> (String, Vec<String>) {
        let world = MinimalWorld::new(src);
        let warned = compile::<HtmlDocument>(&world);
        let doc = warned.output.expect("HTML compile succeeds");
        let rendered =
            html(&doc, &HtmlOptions::default()).expect("HTML serialize succeeds");
        let warnings =
            warned.warnings.into_iter().map(|w| w.message.to_string()).collect();
        (rendered, warnings)
    }

    #[test]
    fn html_emphasis_mark_emits_fill_warns_on_offset_and_isolates_footnotes_and_math() {
        let (out, warnings) = compile_html(
            r#"#set text(lang: "zh")
#emphasis-mark(fill: red, offset: 8pt)[甲#footnote[注]$x^2$]"#,
        );
        assert!(
            out.contains("text-emphasis-style: filled dot"),
            "missing style in HTML: {out}"
        );
        assert!(
            out.contains("text-emphasis-color: #ff4136"),
            "missing color in HTML: {out}"
        );
        assert!(
            out.contains("text-emphasis-position: under right"),
            "missing position in HTML: {out}"
        );
        assert!(
            warnings.iter().any(|w| w.contains("emphasis mark offset is ignored")),
            "expected offset warning, got: {warnings:?}"
        );
        assert!(
            out.contains(r#"style="text-emphasis-style: none"><sup role="doc-noteref""#),
            "footnote callout must reset text-emphasis-style: none in HTML: {out}"
        );
        assert!(
            out.contains(r#"<math style="text-emphasis-style: none">"#),
            "inline math must reset text-emphasis-style: none in HTML: {out}"
        );
    }

    #[test]
    fn html_emphasis_mark_preserves_inherited_bottom_on_top_only_clear_and_restores_surviving_side()
     {
        // Clearing top inside bottom must NOT emit `text-emphasis-style: none`.
        let (preserved, _) = compile_html(
            r#"#emphasis-mark(position: bottom)[#emphasis-mark(style: none, position: top)[A]]"#,
        );
        assert!(
            !preserved.contains("text-emphasis-style: none"),
            "top-only clear must not wipe inherited bottom mark in HTML: {preserved}"
        );
        assert!(
            preserved.contains("text-emphasis-position: under right"),
            "expected inherited bottom mark in HTML: {preserved}"
        );

        // Clearing dominant top while bottom is still active restores bottom mark + color.
        let (restored, _) = compile_html(
            r#"#emphasis-mark(position: bottom, fill: blue)[#emphasis-mark(position: top, style: "circle", fill: red)[#emphasis-mark(style: none, position: top)[A]]]"#,
        );
        assert!(
            !restored.contains("text-emphasis-style: none"),
            "restoring surviving bottom side must not emit none: {restored}"
        );
        assert!(
            restored.contains("text-emphasis-style: filled circle"),
            "middle top circle expected: {restored}"
        );
        assert!(
            restored.contains("text-emphasis-color: #0074d9"),
            "surviving bottom blue color must be restored: {restored}"
        );

        // Full `style: none` clears inherited bottom mark, and re-enabling
        // inside it must reset inherited CSS color and position to defaults.
        let (re_enabled, _) = compile_html(
            r#"#emphasis-mark(position: bottom, fill: red)[A #emphasis-mark(style: none)[B #emphasis-mark[C]] D]"#,
        );
        assert!(
            re_enabled.contains("text-emphasis-style: none"),
            "middle style: none must clear inherited mark in HTML: {re_enabled}"
        );
        assert!(
            re_enabled.contains(
                r#"style="text-emphasis-color: currentcolor; text-emphasis-position: over right; text-emphasis-style: filled dot">C</span>"#
            ),
            "innermost re-enabled English mark after style: none must reset color and position: {re_enabled}"
        );
    }

    #[test]
    fn emphasis_mark_rejects_out_of_range_offset_cleanly() {
        let world = MinimalWorld::new(r#"#emphasis-mark(offset: 1e40pt)[A]"#);
        let warned_html = compile::<HtmlDocument>(&world);
        assert!(
            warned_html.output.is_err(),
            "out-of-range offset must fail cleanly in HTML target"
        );
        let warned_paged = compile::<typst_layout::PagedDocument>(&world);
        assert!(
            warned_paged.output.is_err(),
            "out-of-range offset must fail cleanly in paged target"
        );
    }
}

#[cfg(test)]
mod editor_metadata_tests {
    use super::*;
    use typst_layout::PagedDocument;
    use typst_library::diag::FileResult;
    use typst_library::foundations::{Bytes, Datetime, Duration};
    use typst_library::layout::{Abs, Frame, FrameItem, LineMetadata, Point};
    use typst_library::text::{Font, FontBook};
    use typst_syntax::{RootedPath, Source, VirtualPath, VirtualRoot};
    use typst_utils::LazyHash;

    struct FeatureWorld {
        library: LazyHash<Library>,
        book: LazyHash<FontBook>,
        fonts: Vec<Font>,
        source: Source,
    }

    impl FeatureWorld {
        fn new(text: &str, features: Features) -> Self {
            let library = Library::builder().with_features(features).build();
            let fonts: Vec<Font> = typst_assets::fonts()
                .flat_map(|data| Font::iter(Bytes::new(data)))
                .collect();
            let book = FontBook::from_fonts(&fonts);
            let id = FileId::new(RootedPath::new(
                VirtualRoot::Project,
                VirtualPath::new("main.typ").unwrap(),
            ));
            Self {
                library: LazyHash::new(library),
                book: LazyHash::new(book),
                fonts,
                source: Source::new(id, text.into()),
            }
        }
    }

    impl World for FeatureWorld {
        fn library(&self) -> &LazyHash<Library> {
            &self.library
        }
        fn book(&self) -> &LazyHash<FontBook> {
            &self.book
        }
        fn main(&self) -> FileId {
            self.source.id()
        }
        fn source(&self, id: FileId) -> FileResult<Source> {
            if id == self.source.id() {
                Ok(self.source.clone())
            } else {
                Err(FileError::NotFound(id.vpath().get_without_slash().into()))
            }
        }
        fn file(&self, id: FileId) -> FileResult<Bytes> {
            Err(FileError::NotFound(id.vpath().get_without_slash().into()))
        }
        fn font(&self, index: usize) -> Option<Font> {
            self.fonts.get(index).cloned()
        }
        fn today(&self, _: Option<Duration>) -> Option<Datetime> {
            None
        }
    }

    #[derive(Debug)]
    struct CapturedLine {
        origin: Point,
        baseline: Abs,
        meta: LineMetadata,
    }

    fn collect_line_metas(frame: &Frame, origin: Point, out: &mut Vec<CapturedLine>) {
        if let Some(meta) = frame.line_meta() {
            out.push(CapturedLine { origin, baseline: frame.baseline(), meta: *meta });
            return;
        }
        for (pos, item) in frame.items() {
            if let FrameItem::Group(group) = item {
                collect_line_metas(&group.frame, origin + *pos, out);
            }
        }
    }

    #[test]
    fn editor_metadata_is_disabled_by_default() {
        let src = r#"#set page(width: 200pt, height: 200pt, margin: 20pt)
Hello#linebreak()#linebreak()World"#;
        let world = FeatureWorld::new(src, Features::none());
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut lines = Vec::new();
        for page in doc.pages() {
            collect_line_metas(&page.frame, Point::zero(), &mut lines);
        }
        assert!(lines.is_empty(), "default features must not emit line metadata");
    }

    #[test]
    fn editor_metadata_emits_lines_blank_breaks_footnotes_and_preserves_comemo() {
        let src = r#"#set page(width: 240pt, height: 320pt, margin: 20pt)
#set text(size: 12pt)
#set par(first-line-indent: (amount: 24pt, all: true))
#[#linebreak()#parbreak()]
#[Alpha#linebreak()#linebreak()#parbreak()]
#align(center)[Centered#linebreak()#linebreak()]
#[Note#footnote[#linebreak()]#footnote[First#linebreak()#linebreak()]#parbreak()]"#;

        let world_off = FeatureWorld::new(src, Features::none());
        let doc_off = compile::<PagedDocument>(&world_off)
            .output
            .expect("compile off succeeds");

        let world_on =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc_on = compile::<PagedDocument>(&world_on)
            .output
            .expect("compile on succeeds");

        assert_eq!(doc_off.pages().len(), doc_on.pages().len());

        let mut lines = Vec::new();
        collect_line_metas(&doc_on.pages()[0].frame, Point::zero(), &mut lines);

        // Expect:
        // 0: empty indented paragraph (`#linebreak()`) -> blank, x = 24pt
        // 1: "Alpha" -> visible, has linebreak
        // 2: trailing blank after Alpha -> blank, x = 0pt (not first line)
        // 3: "Centered" -> visible, has linebreak
        // 4: centered trailing blank -> blank, x near page center (120pt)
        // 5: "Note12" -> visible
        // 6: footnote 1 (`#linebreak()`) -> 1 line, linebreak with 0.85em font size
        // 7: footnote 2 line 1 ("First") -> visible, has linebreak
        // 8: footnote 2 line 2 (trailing blank) -> blank, 0.85em font size
        assert_eq!(lines.len(), 9, "unexpected line count: {lines:#?}");

        // 0: empty paragraph with first-line indent
        assert!(!lines[0].meta.has_visible_content);
        assert!(lines[0].baseline > Abs::zero());
        let lb0 = lines[0].meta.linebreak.expect("empty paragraph linebreak");
        assert!(!lb0.span.is_detached());
        assert!((lb0.x.to_pt() - 24.0).abs() < 0.05, "lb0.x={:?}", lb0.x);
        assert!((lb0.font_size.to_pt() - 12.0).abs() < 0.05);
        assert_eq!(lb0.ascent, lines[1].meta.ascent);
        assert_eq!(lb0.descent, lines[1].meta.descent);
        assert!(lb0.ascent > Abs::zero() && lb0.descent > Abs::zero());

        // 1 & 2: Alpha + trailing blank line
        assert!(lines[1].meta.has_visible_content);
        assert!(lines[1].meta.linebreak.is_some());
        assert!(!lines[2].meta.has_visible_content);
        let lb2 = lines[2].meta.linebreak.expect("trailing blank linebreak");
        assert!((lb2.x.to_pt() - 0.0).abs() < 0.05, "lb2.x={:?}", lb2.x);
        assert!(lines[2].origin.y > lines[1].origin.y);

        // 3 & 4: Centered + centered trailing blank line
        assert!(lines[3].meta.has_visible_content);
        assert!(!lines[4].meta.has_visible_content);
        let lb4 = lines[4].meta.linebreak.expect("centered blank linebreak");
        let abs_lb4_x = (lines[4].origin.x + lb4.x).to_pt();
        assert!(
            (abs_lb4_x - 120.0).abs() < 0.5,
            "centered blank caret x should sit at page center 120pt, got {abs_lb4_x}"
        );

        // 6: empty footnote -> linebreak font size is 0.85 * 12pt = 10.2pt
        let lb6 = lines[6].meta.linebreak.expect("empty footnote linebreak");
        assert!(
            (lb6.font_size.to_pt() - 10.2).abs() < 0.1,
            "empty footnote linebreak font size should be 10.2pt, got {:?}",
            lb6.font_size
        );

        // 7 & 8: footnote with trailing newline produces 2 lines without #h(0.001pt)
        assert!(lines[7].meta.has_visible_content);
        assert!(!lines[8].meta.has_visible_content);
        assert!(lines[8].origin.y > lines[7].origin.y);
        let lb8 = lines[8].meta.linebreak.expect("footnote trailing blank");
        assert!((lb8.font_size.to_pt() - 10.2).abs() < 0.1);

        // Verify incremental comemo recompile after edit updates line metadata cleanly
        let mut world_inc = world_on;
        world_inc.source.replace(
            "#set page(width: 240pt, height: 320pt, margin: 20pt)\n#set text(size: 16pt)\n#[Updated#linebreak()#linebreak()#parbreak()]",
        );
        let doc_inc = compile::<PagedDocument>(&world_inc)
            .output
            .expect("incremental compile succeeds");
        let mut inc_lines = Vec::new();
        collect_line_metas(&doc_inc.pages()[0].frame, Point::zero(), &mut inc_lines);
        assert_eq!(inc_lines.len(), 2, "unexpected inc lines: {inc_lines:#?}");
        assert!((inc_lines[0].meta.font_size.to_pt() - 16.0).abs() < 0.05);
        assert!(!inc_lines[1].meta.has_visible_content);
        let inc_lb = inc_lines[1].meta.linebreak.expect("inc trailing lb");
        assert!((inc_lb.font_size.to_pt() - 16.0).abs() < 0.05);
    }

    #[test]
    fn editor_metadata_preserves_clipped_and_transformed_empty_block_pagination_parity() {
        fn has_text(frame: &Frame, needle: &str) -> bool {
            for (_, item) in frame.items() {
                match item {
                    FrameItem::Text(text) if text.text.contains(needle) => return true,
                    FrameItem::Group(group) if has_text(&group.frame, needle) => {
                        return true;
                    }
                    _ => {}
                }
            }
            false
        }

        for empty_wrapper in [
            "#block(clip: true)[#linebreak()]",
            "#scale(200%)[#linebreak()]",
            "#rotate(15deg)[#linebreak()]",
            "#block(clip: true)[#block[#linebreak()]]",
        ] {
            let source = format!(
                r#"
#set page(width: 200pt, height: 100pt, margin: 16pt)
#set text(size: 12pt)
#v(40pt)
#block(sticky: true)[StickyHeading]
{empty_wrapper}
#block(height: 45pt)[Body]
"#
            );

            let world_off = FeatureWorld::new(&source, Features::default());
            let doc_off = compile::<PagedDocument>(&world_off)
                .output
                .expect("off compile succeeds");

            let world_on = FeatureWorld::new(
                &source,
                Features::from_iter([Feature::EditorMetadata]),
            );
            let doc_on = compile::<PagedDocument>(&world_on)
                .output
                .expect("on compile succeeds");

            assert_eq!(
                doc_on.pages().len(),
                doc_off.pages().len(),
                "page count mismatch for {empty_wrapper}"
            );
            let off_heading_page = doc_off
                .pages()
                .iter()
                .position(|p| has_text(&p.frame, "StickyHeading"));
            let on_heading_page = doc_on
                .pages()
                .iter()
                .position(|p| has_text(&p.frame, "StickyHeading"));
            assert_eq!(
                on_heading_page, off_heading_page,
                "StickyHeading page mismatch for {empty_wrapper}"
            );
        }

        // Frame::retain must refresh `has_editor_meta` if a caller mutates an
        // item into an editor-metadata-only soft group.
        let mut leaf = Frame::soft(typst_library::layout::Size::zero());
        leaf.set_line_meta(LineMetadata {
            ascent: Abs::pt(10.0),
            descent: Abs::pt(2.0),
            font_size: Abs::pt(12.0),
            has_visible_content: false,
            linebreak: None,
        });
        let mut parent = Frame::soft(typst_library::layout::Size::zero());
        parent.push(
            Point::zero(),
            FrameItem::Group(typst_library::layout::GroupItem::new(Frame::soft(
                typst_library::layout::Size::zero(),
            ))),
        );
        assert!(!parent.is_content_empty());
        parent.retain(|item| {
            *item = FrameItem::Group(typst_library::layout::GroupItem::new(leaf.clone()));
            true
        });
        assert!(parent.is_content_empty());
    }
}
