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
    use typst_library::layout::{
        Abs, Dir, FlowAreaKind, FlowAreaMetadata, Frame, FrameItem, LineMetadata, Point,
        ShapedCluster, Size, TextRunMetadata,
    };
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

    fn collect_text_run_metas(
        frame: &Frame,
        origin: Point,
        out: &mut Vec<(Point, TextRunMetadata)>,
    ) {
        if let Some(meta) = frame.text_run_meta() {
            out.push((origin, meta.clone()));
        }
        for (pos, item) in frame.items() {
            if let FrameItem::Group(group) = item {
                collect_text_run_metas(&group.frame, origin + *pos, out);
            }
        }
    }

    #[test]
    fn editor_metadata_is_disabled_by_default() {
        let src = r#"#set page(width: 200pt, height: 200pt, margin: 20pt)
Hello office#linebreak()#linebreak()World"#;
        let world = FeatureWorld::new(src, Features::none());
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut lines = Vec::new();
        let mut runs = Vec::new();
        for page in doc.pages() {
            collect_line_metas(&page.frame, Point::zero(), &mut lines);
            collect_text_run_metas(&page.frame, Point::zero(), &mut runs);
        }
        assert!(lines.is_empty(), "default features must not emit line metadata");
        assert!(runs.is_empty(), "default features must not emit text run metadata");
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
            dir: Dir::LTR,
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

    #[derive(Debug)]
    struct CapturedTableCell {
        page: usize,
        origin: Point,
        meta: typst_library::layout::TableCellMetadata,
    }

    fn collect_table_cell_metas(
        page: usize,
        frame: &Frame,
        origin: Point,
        out: &mut Vec<CapturedTableCell>,
    ) {
        if let Some(meta) = frame.table_cell_meta() {
            out.push(CapturedTableCell { page, origin, meta: *meta });
        }
        for (pos, item) in frame.items() {
            if let FrameItem::Group(group) = item {
                collect_table_cell_metas(page, &group.frame, origin + *pos, out);
            }
        }
    }

    fn flatten_visual_signature(frame: &Frame, origin: Point, out: &mut Vec<String>) {
        for (pos, item) in frame.items() {
            let p = origin + *pos;
            match item {
                FrameItem::Group(group) => {
                    flatten_visual_signature(&group.frame, p, out);
                }
                FrameItem::Text(text) => {
                    out.push(format!(
                        "T({:.3},{:.3},{:?},{:.3})",
                        p.x.to_pt(),
                        p.y.to_pt(),
                        text.text,
                        text.size.to_pt(),
                    ));
                }
                FrameItem::Shape(shape, _) => {
                    out.push(format!(
                        "S({:.3},{:.3},{:?})",
                        p.x.to_pt(),
                        p.y.to_pt(),
                        shape.geometry,
                    ));
                }
                FrameItem::Image(_, size, _) => {
                    out.push(format!(
                        "I({:.3},{:.3},{:.3}x{:.3})",
                        p.x.to_pt(),
                        p.y.to_pt(),
                        size.x.to_pt(),
                        size.y.to_pt(),
                    ));
                }
                FrameItem::Link(_, size) => {
                    out.push(format!(
                        "L({:.3},{:.3},{:.3}x{:.3})",
                        p.x.to_pt(),
                        p.y.to_pt(),
                        size.x.to_pt(),
                        size.y.to_pt(),
                    ));
                }
                FrameItem::Tag(_) => {}
            }
        }
    }

    #[test]
    fn editor_metadata_emits_exact_table_cell_bounds_and_visual_parity() {
        let src = r#"#set page(width: 260pt, height: 260pt, margin: 20pt)
#set text(size: 10pt)
#table(
  columns: (80pt, 60pt, 60pt),
  rows: (20pt, 25pt, 30pt),
  column-gutter: 5pt,
  row-gutter: 4pt,
  table.cell(colspan: 2, rowspan: 2)[Merged],
  table.cell[],
  table.cell[#linebreak()],
  table.cell[L],
  table.cell[M],
  table.cell[R],
)
#grid(
  columns: (50pt, 50pt),
  rows: (15pt,),
  [G0], [],
)"#;

        let world_off = FeatureWorld::new(src, Features::none());
        let doc_off = compile::<PagedDocument>(&world_off)
            .output
            .expect("compile off succeeds");

        let mut off_cells = Vec::new();
        for (i, page) in doc_off.pages().iter().enumerate() {
            collect_table_cell_metas(i, &page.frame, Point::zero(), &mut off_cells);
        }
        assert!(off_cells.is_empty(), "default features must not emit TableCellMetadata");

        let world_on =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc_on = compile::<PagedDocument>(&world_on)
            .output
            .expect("compile on succeeds");

        assert_eq!(doc_off.pages().len(), doc_on.pages().len());
        let mut sig_off = Vec::new();
        let mut sig_on = Vec::new();
        flatten_visual_signature(&doc_off.pages()[0].frame, Point::zero(), &mut sig_off);
        flatten_visual_signature(&doc_on.pages()[0].frame, Point::zero(), &mut sig_on);
        assert_eq!(sig_on, sig_off, "TableCellMetadata must have zero visual impact");

        // Only TableCell emits TableCellMetadata; generic #grid cells are untouched.
        let mut table_cells = Vec::new();
        collect_table_cell_metas(
            0,
            &doc_on.pages()[0].frame,
            Point::zero(),
            &mut table_cells,
        );
        assert_eq!(table_cells.len(), 6, "unexpected table cells: {table_cells:#?}");

        let find_table = |x: usize, y: usize| {
            table_cells
                .iter()
                .find(|c| c.meta.x == x && c.meta.y == y)
                .expect("expected table cell")
        };

        // Merged cell spans cols 0..2 (80 + 5 + 60 = 145pt) and rows 0..2 (20 + 4 + 25 = 49pt).
        let merged = find_table(0, 0);
        assert_eq!(merged.meta.colspan, 2);
        assert_eq!(merged.meta.rowspan, 2);
        assert!((merged.origin.x.to_pt() - 20.0).abs() < 0.05);
        assert!((merged.origin.y.to_pt() - 20.0).abs() < 0.05);
        assert!((merged.meta.size.x.to_pt() - 145.0).abs() < 0.05);
        assert!((merged.meta.size.y.to_pt() - 49.0).abs() < 0.05);

        // Completely empty cell at (2, 0) keeps exact 60x20 bounds without any strut.
        let empty = find_table(2, 0);
        assert!((empty.origin.x.to_pt() - 170.0).abs() < 0.05);
        assert!((empty.origin.y.to_pt() - 20.0).abs() < 0.05);
        assert!((empty.meta.size.x.to_pt() - 60.0).abs() < 0.05);
        assert!((empty.meta.size.y.to_pt() - 20.0).abs() < 0.05);

        // Blank-linebreak cell at (2, 1) keeps exact 60x25 bounds.
        let blank_lb = find_table(2, 1);
        assert!((blank_lb.origin.x.to_pt() - 170.0).abs() < 0.05);
        assert!((blank_lb.origin.y.to_pt() - 44.0).abs() < 0.05);
        assert!((blank_lb.meta.size.x.to_pt() - 60.0).abs() < 0.05);
        assert!((blank_lb.meta.size.y.to_pt() - 25.0).abs() < 0.05);

        // Bottom row cells at y=2: x=20..100, 105..165, 170..230, y=73..103.
        let r2c0 = find_table(0, 2);
        assert!((r2c0.origin.x.to_pt() - 20.0).abs() < 0.05);
        assert!((r2c0.origin.y.to_pt() - 73.0).abs() < 0.05);
        assert!((r2c0.meta.size.x.to_pt() - 80.0).abs() < 0.05);
        assert!((r2c0.meta.size.y.to_pt() - 30.0).abs() < 0.05);

        // Incremental comemo recompile keeps TableCellMetadata accurate.
        let mut world_inc = world_on;
        world_inc.source.replace(
            "#set page(width: 260pt, height: 260pt, margin: 20pt)\n#table(columns: (90pt, 70pt), rows: (22pt,), [], [X])",
        );
        let doc_inc = compile::<PagedDocument>(&world_inc)
            .output
            .expect("inc compile succeeds");
        let mut inc_cells = Vec::new();
        collect_table_cell_metas(
            0,
            &doc_inc.pages()[0].frame,
            Point::zero(),
            &mut inc_cells,
        );
        assert_eq!(inc_cells.len(), 2);
        assert!((inc_cells[0].meta.size.x.to_pt() - 90.0).abs() < 0.05);
        assert!((inc_cells[0].meta.size.y.to_pt() - 22.0).abs() < 0.05);
        assert!((inc_cells[1].origin.x.to_pt() - 110.0).abs() < 0.05);
        assert!((inc_cells[1].meta.size.x.to_pt() - 70.0).abs() < 0.05);
    }

    #[test]
    fn editor_metadata_emits_multipage_split_row_and_rowspan_continuation_slices() {
        let long_lines =
            (1..=30).map(|i| format!("Line {i}")).collect::<Vec<_>>().join("\\ ");
        let src = format!(
            r#"#set page(width: 260pt, height: 180pt, margin: 20pt)
#set text(size: 10pt)
#table(
  columns: (60pt, 140pt),
  table.header(
    table.cell[H0],
    table.cell[H1],
  ),
  table.cell[],
  table.cell[{long_lines}],
  table.cell(rowspan: 2)[Span],
  table.cell[R2],
  table.cell[R3],
)"#
        );

        let world_off = FeatureWorld::new(&src, Features::none());
        let doc_off = compile::<PagedDocument>(&world_off)
            .output
            .expect("compile off succeeds");
        let world_on =
            FeatureWorld::new(&src, Features::from_iter([Feature::EditorMetadata]));
        let doc_on = compile::<PagedDocument>(&world_on)
            .output
            .expect("compile on succeeds");

        assert_eq!(doc_off.pages().len(), doc_on.pages().len());
        assert!(doc_on.pages().len() >= 2, "expected multi-page table");
        for (p_off, p_on) in doc_off.pages().iter().zip(doc_on.pages().iter()) {
            let mut sig_off = Vec::new();
            let mut sig_on = Vec::new();
            flatten_visual_signature(&p_off.frame, Point::zero(), &mut sig_off);
            flatten_visual_signature(&p_on.frame, Point::zero(), &mut sig_on);
            assert_eq!(sig_on, sig_off, "multipage visual parity mismatch");
        }

        let mut cells = Vec::new();
        for (i, page) in doc_on.pages().iter().enumerate() {
            collect_table_cell_metas(i, &page.frame, Point::zero(), &mut cells);
        }

        // Empty sibling cell (0, 1) in split body row must emit slices on page 0 and page 1
        // sharing the exact same Location and matching the tall sibling (1, 1) heights.
        let empty_slices: Vec<_> =
            cells.iter().filter(|c| c.meta.x == 0 && c.meta.y == 1).collect();
        let tall_slices: Vec<_> =
            cells.iter().filter(|c| c.meta.x == 1 && c.meta.y == 1).collect();
        assert_eq!(empty_slices.len(), tall_slices.len());
        assert!(empty_slices.len() >= 2);
        let shared_loc = empty_slices[0].meta.location.expect("cell location");
        for (idx, (empty_s, tall_s)) in
            empty_slices.iter().zip(tall_slices.iter()).enumerate()
        {
            assert_eq!(empty_s.page, tall_s.page);
            assert_eq!(empty_s.meta.slice_index, idx);
            assert_eq!(empty_s.meta.location, Some(shared_loc));
            assert!((empty_s.origin.x.to_pt() - 20.0).abs() < 0.05);
            assert!((empty_s.meta.size.x.to_pt() - 60.0).abs() < 0.05);
            assert!((empty_s.origin.y.to_pt() - tall_s.origin.y.to_pt()).abs() < 0.05);
            assert!(
                (empty_s.meta.size.y.to_pt() - tall_s.meta.size.y.to_pt()).abs() < 0.05
            );
        }

        // Repeated header cells on page 1 have is_repeated == true and distinct location.
        let hdr_p0 = cells
            .iter()
            .find(|c| c.page == 0 && c.meta.x == 0 && c.meta.y == 0)
            .expect("header p0");
        let hdr_p1 = cells
            .iter()
            .find(|c| c.page == 1 && c.meta.x == 0 && c.meta.y == 0)
            .expect("header p1");
        assert!(!hdr_p0.meta.is_repeated);
        assert!(hdr_p1.meta.is_repeated);
        assert_ne!(hdr_p0.meta.location, hdr_p1.meta.location);

        // Also test a short breakable rowspan cell whose spanned rows break across pages.
        let rowspan_src = r#"#set page(width: 240pt, height: 120pt, margin: 20pt)
#set text(size: 10pt)
#table(
  columns: (60pt, 120pt),
  rows: (45pt, 45pt),
  table.cell(rowspan: 2, breakable: true)[Short],
  table.cell[Row A],
  table.cell[Row B],
)"#;
        let rs_world = FeatureWorld::new(
            rowspan_src,
            Features::from_iter([Feature::EditorMetadata]),
        );
        let rs_doc = compile::<PagedDocument>(&rs_world)
            .output
            .expect("rowspan compile succeeds");
        assert_eq!(rs_doc.pages().len(), 2);
        let mut rs_cells = Vec::new();
        for (i, page) in rs_doc.pages().iter().enumerate() {
            collect_table_cell_metas(i, &page.frame, Point::zero(), &mut rs_cells);
        }
        let span_slices: Vec<_> =
            rs_cells.iter().filter(|c| c.meta.x == 0 && c.meta.y == 0).collect();
        assert_eq!(span_slices.len(), 2, "expected 2 rowspan slices: {span_slices:#?}");
        assert_eq!(span_slices[0].page, 0);
        assert_eq!(span_slices[1].page, 1);
        assert_eq!(span_slices[0].meta.slice_index, 0);
        assert_eq!(span_slices[1].meta.slice_index, 1);
        assert_eq!(span_slices[0].meta.location, span_slices[1].meta.location);
        assert!((span_slices[0].meta.size.y.to_pt() - 45.0).abs() < 0.05);
        assert!((span_slices[1].meta.size.y.to_pt() - 45.0).abs() < 0.05);
    }

    #[test]
    fn editor_metadata_table_clipped_blank_line_preserves_pagination_parity() {
        let src = r#"#set page(width: 300pt, height: 160pt, margin: 20pt)
#set text(size: 10pt)
#v(100pt)
#table(
  columns: (120pt, 120pt),
  table.cell[
    #block(clip: true, height: 11pt)[#linebreak()]
    #block(height: 72pt)[Tall cell content]
  ],
  table.cell[Sibling],
)
#block(height: 26pt)[After table]"#;

        let world_off = FeatureWorld::new(src, Features::none());
        let doc_off = compile::<PagedDocument>(&world_off)
            .output
            .expect("compile off succeeds");
        let world_on =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc_on = compile::<PagedDocument>(&world_on)
            .output
            .expect("compile on succeeds");

        assert_eq!(
            doc_on.pages().len(),
            doc_off.pages().len(),
            "Feature::EditorMetadata must not change table pagination on clipped blank lines"
        );
        for (p_off, p_on) in doc_off.pages().iter().zip(doc_on.pages().iter()) {
            let mut sig_off = Vec::new();
            let mut sig_on = Vec::new();
            flatten_visual_signature(&p_off.frame, Point::zero(), &mut sig_off);
            flatten_visual_signature(&p_on.frame, Point::zero(), &mut sig_on);
            assert_eq!(sig_on, sig_off, "clipped blank line visual parity mismatch");
        }
    }

    #[test]
    fn editor_metadata_table_cell_rtl_and_is_content_empty_parity() {
        use typst_library::layout::{Size, TableCellMetadata};

        // RTL column positioning matches Typst's RTL cell placement.
        let rtl_src = r#"#set page(width: 240pt, height: 160pt, margin: 20pt)
#set text(size: 10pt, dir: rtl)
#table(
  columns: (60pt, 100pt),
  rows: (24pt,),
  table.cell[A],
  table.cell[B],
)"#;
        let world_on =
            FeatureWorld::new(rtl_src, Features::from_iter([Feature::EditorMetadata]));
        let doc_on = compile::<PagedDocument>(&world_on)
            .output
            .expect("rtl compile succeeds");
        let mut cells = Vec::new();
        collect_table_cell_metas(0, &doc_on.pages()[0].frame, Point::zero(), &mut cells);
        assert_eq!(cells.len(), 2);
        let c0 = cells.iter().find(|c| c.meta.x == 0).expect("rtl col 0");
        let c1 = cells.iter().find(|c| c.meta.x == 1).expect("rtl col 1");
        // Content area is x=20..220; RTL right-aligns the 160pt table to x=60..220:
        // col 0 (60pt) sits at 160..220, col 1 (100pt) sits at 60..160.
        assert!((c0.origin.x.to_pt() - 160.0).abs() < 0.05, "c0={c0:?}");
        assert!((c0.meta.size.x.to_pt() - 60.0).abs() < 0.05);
        assert!((c1.origin.x.to_pt() - 60.0).abs() < 0.05, "c1={c1:?}");
        assert!((c1.meta.size.x.to_pt() - 100.0).abs() < 0.05);

        // Empty TableCellMetadata wrapper frames report is_content_empty() == true.
        let mut empty_cell = Frame::soft(Size::new(Abs::pt(50.0), Abs::pt(20.0)));
        empty_cell.set_table_cell_meta(TableCellMetadata {
            location: None,
            size: Size::new(Abs::pt(50.0), Abs::pt(20.0)),
            x: 0,
            y: 0,
            colspan: 1,
            rowspan: 1,
            is_repeated: false,
            slice_index: 1,
        });
        let mut parent = Frame::soft(Size::new(Abs::pt(50.0), Abs::pt(20.0)));
        parent.push_frame(Point::zero(), empty_cell);
        assert!(!parent.is_empty());
        assert!(parent.is_content_empty());
    }

    #[test]
    fn editor_metadata_emits_unsplit_clusters_directions_quotes_and_respects_hide() {
        let src = r#"#set page(width: 320pt, height: 320pt, margin: 20pt)
#set text(font: "Libertinus Serif", size: 12pt)
#block[office]
#block[q q\u{0301} a a\u{0301}\u{0323}]
#block[#text(lang: "fr")[a"b"c]]
#block[#text(lang: "ar")[ffi]]
#block[#text(lang: "ar")[لا]]
#block[#set text(dir: rtl); #text(dir: ltr)[office]]
#block[#hide[hidden]]
"#;
        let world =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut runs = Vec::new();
        collect_text_run_metas(&doc.pages()[0].frame, Point::zero(), &mut runs);

        // Expect 6 visible runs: "office", GPOS marks, French quotes, ar-lang LTR "ffi",
        // ar-lang RTL "لا", and RTL-block embedded LTR "office".
        // "#hide[hidden]" must emit zero text_run_meta clusters.
        assert_eq!(runs.len(), 6, "unexpected text runs: {runs:#?}");

        // 1. "office" -> ["o", "ffi", "c", "e"] in LTR.
        let (_, office) = &runs[0];
        assert_eq!(office.dir, Dir::LTR);
        let office_texts: Vec<&str> =
            office.clusters.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(office_texts, vec!["o", "ffi", "c", "e"]);

        // 2. GPOS combining marks stay coalesced in one cluster with exact base-width parity.
        let (_, gpos) = &runs[1];
        let gpos_texts: Vec<&str> =
            gpos.clusters.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(
            gpos_texts,
            vec!["q", " ", "q\u{0301}", " ", "a", " ", "a\u{0301}\u{0323}"]
        );
        assert!(
            (gpos.clusters[2].width - gpos.clusters[0].width).abs() < Abs::pt(0.05),
            "q\\u{{0301}} width {:?} drifted from plain q {:?}",
            gpos.clusters[2].width,
            gpos.clusters[0].width
        );
        assert!(
            (gpos.clusters[6].width - gpos.clusters[4].width).abs() < Abs::pt(0.05),
            "a\\u{{0301}}\\u{{0323}} width {:?} drifted from plain a {:?}",
            gpos.clusters[6].width,
            gpos.clusters[4].width
        );
        assert_eq!(gpos.clusters[2].baseline, gpos.clusters[0].baseline);
        assert_eq!(gpos.clusters[6].baseline, gpos.clusters[4].baseline);

        // 3. French smart quotes coalesce guillemet + narrow no-break space into single clusters.
        let (_, french) = &runs[2];
        let french_texts: Vec<&str> =
            french.clusters.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(french_texts.len(), 5, "french clusters: {french_texts:?}");
        assert_eq!(french_texts[0], "a");
        assert!(french_texts[1].starts_with('«') && french_texts[1].chars().count() == 2);
        assert_eq!(french_texts[2], "b");
        assert!(french_texts[3].ends_with('»') && french_texts[3].chars().count() == 2);
        assert_eq!(french_texts[4], "c");
        assert_eq!(french.clusters[1].span.1, 0);
        assert_eq!(french.clusters[3].span.1, 0);

        // 4. `#text(lang: "ar")[ffi]` inside an LTR page has true Dir::LTR and unshifted sub_offset 0.
        let (_, ar_ffi) = &runs[3];
        assert_eq!(ar_ffi.dir, Dir::LTR);
        assert_eq!(ar_ffi.clusters.len(), 1);
        assert_eq!(
            ar_ffi.clusters[0]
                .text
                .trim_matches(['\u{202A}', '\u{202B}', '\u{202C}']),
            "ffi"
        );
        assert_eq!(
            ar_ffi.clusters[0].span.1, 0,
            "bidi embedding must not shift sub_offset"
        );

        // 5. `#text(lang: "ar")[لا]` inside an LTR page has true Dir::RTL and unshifted sub_offset 0.
        let (_, ar_la) = &runs[4];
        assert_eq!(ar_la.dir, Dir::RTL);
        assert!(!ar_la.clusters.is_empty());
        assert!(
            ar_la.clusters.iter().any(|c| c.span.1 == 0),
            "expected unshifted sub_offset 0 on RTL run: {ar_la:#?}"
        );

        // 6. `#text(dir: ltr)[office]` inside an RTL block has true Dir::LTR and unshifted offsets.
        let (_, rtl_embedded_ltr) = &runs[5];
        assert_eq!(rtl_embedded_ltr.dir, Dir::LTR);
        let embedded_texts: Vec<&str> = rtl_embedded_ltr
            .clusters
            .iter()
            .map(|c| c.text.trim_matches(['\u{202A}', '\u{202B}', '\u{202C}']))
            .collect();
        assert_eq!(embedded_texts, vec!["o", "ffi", "c", "e"]);
        assert_eq!(rtl_embedded_ltr.clusters[0].span.1, 0);
        assert_eq!(rtl_embedded_ltr.clusters[1].span.1, 1);
    }

    #[test]
    fn editor_metadata_translate_updates_text_run_cluster_anchors() {
        let src = r#"#set page(width: 200pt, height: 100pt, margin: 10pt)
#set text(font: "Libertinus Serif", size: 12pt)
office"#;
        let world =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut runs = Vec::new();
        collect_text_run_metas(&doc.pages()[0].frame, Point::zero(), &mut runs);
        assert_eq!(runs.len(), 1);
        let original = runs[0].1.clone();

        let mut frame =
            Frame::soft(typst_library::layout::Size::new(Abs::pt(80.0), Abs::pt(20.0)));
        frame.set_text_run_meta(original.clone());
        frame.translate(Point::new(Abs::pt(7.5), Abs::pt(3.25)));
        let shifted = frame.text_run_meta().expect("retained after translate");
        assert_eq!(shifted.clusters[0].x, original.clusters[0].x + Abs::pt(7.5));
        assert_eq!(
            shifted.clusters[0].baseline,
            original.clusters[0].baseline + Abs::pt(3.25)
        );
        frame.translate_visual(Point::new(Abs::pt(1.5), Abs::pt(2.0)));
        let shifted2 = frame.text_run_meta().expect("retained after translate_visual");
        assert_eq!(shifted2.clusters[0].x, original.clusters[0].x + Abs::pt(9.0));
        assert_eq!(
            shifted2.clusters[0].baseline,
            original.clusters[0].baseline + Abs::pt(5.25)
        );
    }

    #[test]
    fn editor_metadata_coalesces_cross_run_graphemes_and_preserves_multi_span_clusters() {
        let src = r#"#set page(width: 320pt, height: 360pt, margin: 20pt)
#set text(font: "Libertinus Serif", size: 12pt)
#let w = [f]
#let m = [\u{0301}]
#block[#w#w]
#block[#[f]#[fi]]
#block[q#emph[\u{0301}]]
#block[#text(lang: "fr")[a"\u{05B0}b]]
#block[a...\u{05B0}b]
#block[ب\u{064E}\u{0670}]
#block[#m#text(fill: red)[#m]]
#block[q#h(20pt)\u{0301}]
"#;
        let world =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut all_runs = Vec::new();
        collect_text_run_metas(&doc.pages()[0].frame, Point::zero(), &mut all_runs);
        let non_empty: Vec<&TextRunMetadata> = all_runs
            .iter()
            .map(|(_, m)| m)
            .filter(|m| !m.clusters.is_empty())
            .collect();

        // Find runs by their cluster text signatures.
        let find_cluster = |needle: &str| {
            non_empty
                .iter()
                .flat_map(|r| r.clusters.iter())
                .find(|c| c.text == needle)
                .unwrap_or_else(|| panic!("missing cluster {needle:?} in {non_empty:#?}"))
        };

        // 1. `#let w = [f]; #w#w` emits one "ff" ligature cluster with TWO distinct ClusterSpans.
        let ff = find_cluster("ff");
        assert_eq!(ff.spans.len(), 2, "expected 2 pieces for #w#w: {ff:#?}");
        assert_eq!(ff.spans[0].range, 0..1);
        assert_eq!(ff.spans[1].range, 1..2);

        // 2. `#[f]#[fi]` emits one "ffi" ligature cluster with TWO ClusterSpans (`0..1` and `1..3`).
        let ffi = find_cluster("ffi");
        assert_eq!(ffi.spans.len(), 2, "expected 2 pieces for #[f]#[fi]: {ffi:#?}");
        assert_eq!(ffi.spans[0].range, 0..1);
        assert_eq!(ffi.spans[1].range, 1..3);
        assert_ne!(ffi.spans[0].span.0, ffi.spans[1].span.0);

        // 3. `q#emph[\u{0301}]` coalesces across runs into one "q\u{0301}" cluster with 2 spans.
        let q_emph = find_cluster("q\u{0301}");
        assert_eq!(q_emph.spans.len(), 2, "expected 2 pieces for q#emph: {q_emph:#?}");
        assert_eq!(q_emph.spans[0].range, 0..1);
        assert_eq!(q_emph.spans[1].range, 1..3);

        // 4. French `a"\u{05B0}b` and `a...\u{05B0}b` coalesce fallback escaped Hebrew mark.
        let fr_mark = find_cluster("«\u{202F}\u{05B0}");
        assert_eq!(
            fr_mark.spans.len(),
            2,
            "expected 2 pieces for French quote+mark: {fr_mark:#?}"
        );
        assert!(fr_mark.spans[0].is_atomic);
        let sh_mark = find_cluster("…\u{05B0}");
        assert_eq!(
            sh_mark.spans.len(),
            2,
            "expected 2 pieces for shorthand+mark: {sh_mark:#?}"
        );

        // 5. RTL font-fallback `ب\u{064E}\u{0670}` coalesces into a single cluster.
        let ar_clusters: Vec<&ShapedCluster> = non_empty
            .iter()
            .flat_map(|r| r.clusters.iter())
            .filter(|c| c.text.contains('\u{0628}') || c.text.contains('\u{0670}'))
            .collect();
        assert_eq!(
            ar_clusters.len(),
            1,
            "expected 1 coalesced Arabic cluster: {ar_clusters:#?}"
        );
        assert_eq!(ar_clusters[0].text, "ب\u{064E}\u{0670}");

        // 6. `#m#text(fill: red)[#m]` stays isolated (2 clusters) + `q#h(20pt)\u{0301}` stays isolated (1 more `\u{0301}` cluster).
        let bare_acutes: Vec<&ShapedCluster> = non_empty
            .iter()
            .flat_map(|r| r.clusters.iter())
            .filter(|c| c.text == "\u{0301}")
            .collect();
        assert_eq!(
            bare_acutes.len(),
            3,
            "expected 2 isolated #m clusters + 1 post-h(20pt) cluster: {bare_acutes:#?}"
        );
    }

    #[test]
    fn editor_metadata_broken_soft_hyphen_keeps_single_span_and_custom_ligating_quotes_coalesce()
     {
        let src = r#"#set page(width: 240pt, height: 320pt, margin: 20pt)
#set text(font: "Libertinus Serif", size: 12pt)
#block(width: 42pt)[Hello\u{00AD}#emph[W]orld]
#block(width: 25pt)[#set text(lang: "pl"); foo-bar foo-bar]
#block(width: 55pt)[#set text(lang: "en", hyphenate: true); supercalifragilistic]
#block[#set smartquote(quotes: (double: ("fi", "fi"))); f"]
#block[#set smartquote(quotes: (double: ("ia", "ia"))); f"]
#block[#set smartquote(quotes: (double: ("aא", "aא"))); x"y]
#block[#set smartquote(quotes: (double: ("aאa", "aאa"))); x"y]
"#;
        let world =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut all_runs = Vec::new();
        collect_text_run_metas(&doc.pages()[0].frame, Point::zero(), &mut all_runs);
        let clusters: Vec<&ShapedCluster> =
            all_runs.iter().flat_map(|(_, m)| m.clusters.iter()).collect();

        // Explicit soft-hyphen cluster at line break must map to the actual
        // `\u{00AD}` escape span in `Hello\u{00AD}`, NOT `#emph[W]` on the next line.
        let w_cluster = clusters
            .iter()
            .find(|c| c.text == "W")
            .unwrap_or_else(|| panic!("missing W cluster: {clusters:#?}"));
        let shy_clusters: Vec<&&ShapedCluster> =
            clusters.iter().filter(|c| c.text == "\u{00AD}").collect();
        let explicit_shy =
            shy_clusters.iter().find(|c| !c.is_synthetic).unwrap_or_else(|| {
                panic!("missing explicit broken soft-hyphen cluster: {shy_clusters:#?}")
            });
        assert!(!explicit_shy.span.0.is_detached(), "{explicit_shy:#?}");
        assert_eq!(explicit_shy.spans.len(), 1, "{explicit_shy:#?}");
        assert_ne!(
            explicit_shy.spans[0].span.0, w_cluster.span.0,
            "explicit soft hyphen must not steal #emph[W]'s span: shy={explicit_shy:#?}, w={w_cluster:#?}"
        );

        // Automatic discretionary hyphenation (`supercalifragilistic`) must set
        // `is_synthetic = true` with both boundary spans (`before`, `after`) so
        // consumers suppress text cells yet still union wrapping Inline Atoms.
        let auto_shy =
            shy_clusters.iter().find(|c| c.is_synthetic).unwrap_or_else(|| {
                panic!("missing synthetic auto-hyphenation cluster: {shy_clusters:#?}")
            });
        assert!(!auto_shy.span.0.is_detached(), "{auto_shy:#?}");
        assert_eq!(auto_shy.spans.len(), 2, "{auto_shy:#?}");

        // Polish repeated line-start hard hyphen must also set `is_synthetic = true`
        // with both boundary spans (`range.start - 1` and `range.start`).
        let repeated_hard = clusters
            .iter()
            .find(|c| c.text == "-" && c.is_synthetic)
            .unwrap_or_else(|| {
                panic!("missing synthetic Polish repeated hard hyphen: {clusters:#?}")
            });
        assert!(!repeated_hard.span.0.is_detached(), "{repeated_hard:#?}");
        assert_eq!(repeated_hard.spans.len(), 2, "{repeated_hard:#?}");

        // Custom smart quote `("fi", "fi")` ligated with preceding `f` -> one "ffi"
        // cluster with `[0..1 non-atomic, 1..3 atomic]`.
        let ffi_quote = clusters
            .iter()
            .find(|c| c.text == "ffi")
            .unwrap_or_else(|| panic!("missing ffi quote cluster: {clusters:#?}"));
        assert_eq!(ffi_quote.spans.len(), 2, "{ffi_quote:#?}");
        assert_eq!(ffi_quote.spans[0].range, 0..1);
        assert!(!ffi_quote.spans[0].is_atomic);
        assert_eq!(ffi_quote.spans[1].range, 1..3);
        assert!(ffi_quote.spans[1].is_atomic);

        // Custom smart quote `("ia", "ia")` where `f` ligates with `i` and `a`
        // follows in the same atomic quote entry -> coalesced into one "fia"
        // cluster with `[0..1 non-atomic, 1..3 atomic]`.
        let fia_quote = clusters
            .iter()
            .find(|c| c.text == "fia")
            .unwrap_or_else(|| panic!("missing fia quote cluster: {clusters:#?}"));
        assert_eq!(fia_quote.spans.len(), 2, "{fia_quote:#?}");
        assert_eq!(fia_quote.spans[0].range, 0..1);
        assert!(!fia_quote.spans[0].is_atomic);
        assert_eq!(fia_quote.spans[1].range, 1..3);
        assert!(fia_quote.spans[1].is_atomic);

        // Cross-BiDi-run custom smart quotes (`("aא", "aא")` and `("aאa", "aאa")`)
        // must coalesce across LTR/RTL runs into one atomic cluster each.
        for needle in ["aא", "aאa"] {
            let matches: Vec<&&ShapedCluster> =
                clusters.iter().filter(|c| c.text == needle).collect();
            assert_eq!(
                matches.len(),
                1,
                "expected 1 coalesced BiDi quote cluster {needle:?}: {matches:#?}"
            );
            assert_eq!(matches[0].spans.len(), 1, "{:#?}", matches[0]);
            assert_eq!(matches[0].spans[0].range, 0..needle.len());
            assert!(matches[0].spans[0].is_atomic);
        }
    }

    #[test]
    fn editor_metadata_scales_subquadratically_on_long_unbreakable_and_ri_runs() {
        let long_run = "a".repeat(24_001);
        let src = format!(
            "#set page(width: 240pt, height: 240pt, margin: 20pt)\n#set text(font: \"Libertinus Serif\", size: 12pt)\n{long_run}\n"
        );
        let world =
            FeatureWorld::new(&src, Features::from_iter([Feature::EditorMetadata]));
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut all_runs = Vec::new();
        for page in doc.pages() {
            collect_text_run_metas(&page.frame, Point::zero(), &mut all_runs);
        }
        let cluster_count: usize =
            all_runs.iter().map(|(_, meta)| meta.clusters.len()).sum();
        assert_eq!(cluster_count, 24_001);

        // Regional-indicator runs must stay O(n log n) via precomputed
        // paragraph grapheme boundaries (no per-cluster backwards RI parity scan).
        let ri_run = "\u{1F1E6}".repeat(24_000);
        let ri_src = format!(
            "#set page(width: 240pt, height: 240pt, margin: 20pt)\n#set text(font: \"Libertinus Serif\", size: 12pt)\n{ri_run}\n"
        );
        let ri_world =
            FeatureWorld::new(&ri_src, Features::from_iter([Feature::EditorMetadata]));
        let ri_doc = compile::<PagedDocument>(&ri_world)
            .output
            .expect("ri compile succeeds");
        let mut ri_runs = Vec::new();
        for page in ri_doc.pages() {
            collect_text_run_metas(&page.frame, Point::zero(), &mut ri_runs);
        }
        let ri_clusters: usize =
            ri_runs.iter().map(|(_, meta)| meta.clusters.len()).sum();
        let ri_chars: usize = ri_runs
            .iter()
            .flat_map(|(_, meta)| meta.clusters.iter())
            .map(|c| c.text.chars().count())
            .sum();
        assert_eq!(ri_chars, 24_000);
        assert!(
            (12_000..24_000).contains(&ri_clusters),
            "expected intra-line RI pairs to coalesce: {ri_clusters}"
        );
    }

    #[test]
    fn editor_metadata_emits_line_direction_for_ltr_rtl_and_blank_lines() {
        let src = r#"#set page(width: 240pt, height: 240pt, margin: 20pt)
#set text(font: "Libertinus Serif", size: 12pt)
#block[LTR line with #text(dir: rtl)[abc]]
#block[#set text(dir: rtl); RTL line#linebreak()#linebreak()]
#block[#set text(lang: "ar"); ffi]
"#;
        let world =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc = compile::<PagedDocument>(&world).output.expect("compile succeeds");
        let mut lines = Vec::new();
        collect_line_metas(&doc.pages()[0].frame, Point::zero(), &mut lines);
        // 0: LTR paragraph
        // 1: RTL paragraph visible line
        // 2: RTL paragraph trailing blank line
        // 3: lang: "ar" paragraph (auto dir resolves to RTL)
        assert_eq!(lines.len(), 4, "unexpected lines: {lines:#?}");
        assert_eq!(lines[0].meta.dir, Dir::LTR);
        assert_eq!(lines[1].meta.dir, Dir::RTL);
        assert!(lines[1].meta.has_visible_content);
        assert_eq!(lines[2].meta.dir, Dir::RTL);
        assert!(!lines[2].meta.has_visible_content);
        assert_eq!(lines[3].meta.dir, Dir::RTL);
    }

    #[derive(Debug)]
    struct CapturedFlowArea {
        page: usize,
        origin: Point,
        size: Size,
        meta: FlowAreaMetadata,
    }

    fn collect_flow_area_metas(
        page: usize,
        frame: &Frame,
        origin: Point,
        out: &mut Vec<CapturedFlowArea>,
    ) {
        if let Some(meta) = frame.flow_area_meta() {
            out.push(CapturedFlowArea { page, origin, size: frame.size(), meta: *meta });
        }
        for (pos, item) in frame.items() {
            if let FrameItem::Group(group) = item {
                collect_flow_area_metas(page, &group.frame, origin + *pos, out);
            }
        }
    }

    #[test]
    fn editor_metadata_emits_flat_flow_areas_with_zero_visual_diff() {
        let src = r#"#set page(width: 260pt, height: 240pt, margin: 20pt)
#set text(font: "Libertinus Serif", size: 10pt)
#place(top, float: true)[#rect(width: 100%, height: 18pt, fill: gradient.linear(red, blue))[TopFloat]]
Body paragraph#footnote[First footnote body.]
#table(columns: (80pt, 80pt), [CellA], [CellB])
#place(bottom, float: true)[BottomFloat]
"#;

        let world_off = FeatureWorld::new(src, Features::none());
        let doc_off = compile::<PagedDocument>(&world_off)
            .output
            .expect("compile off succeeds");
        let mut off_areas = Vec::new();
        for (i, page) in doc_off.pages().iter().enumerate() {
            collect_flow_area_metas(i, &page.frame, Point::zero(), &mut off_areas);
        }
        assert!(off_areas.is_empty(), "default features must not emit FlowAreaMetadata");

        let world_on =
            FeatureWorld::new(src, Features::from_iter([Feature::EditorMetadata]));
        let doc_on = compile::<PagedDocument>(&world_on)
            .output
            .expect("compile on succeeds");
        assert_eq!(doc_off.pages().len(), doc_on.pages().len());

        let mut sig_off = Vec::new();
        let mut sig_on = Vec::new();
        flatten_visual_signature(&doc_off.pages()[0].frame, Point::zero(), &mut sig_off);
        flatten_visual_signature(&doc_on.pages()[0].frame, Point::zero(), &mut sig_on);
        assert_eq!(sig_on, sig_off, "FlowAreaMetadata must have zero visual impact");

        let mut areas = Vec::new();
        collect_flow_area_metas(0, &doc_on.pages()[0].frame, Point::zero(), &mut areas);
        let kinds: Vec<FlowAreaKind> = areas.iter().map(|a| a.meta.kind).collect();
        assert_eq!(
            kinds,
            vec![
                FlowAreaKind::Float,
                FlowAreaKind::PageBody,
                FlowAreaKind::Float,
                FlowAreaKind::FootnoteArea,
            ],
            "unexpected single-column flow areas: {areas:#?}"
        );
        // Floats, body, and footnote area sit strictly top-to-bottom without overlapping.
        assert!(areas[0].origin.y + areas[0].size.y <= areas[1].origin.y + Abs::pt(0.01));
        assert!(areas[1].origin.y + areas[1].size.y <= areas[2].origin.y + Abs::pt(0.01));
        assert!(areas[2].origin.y + areas[2].size.y <= areas[3].origin.y + Abs::pt(0.01));
        // Table cells never emit FlowAreaMetadata.
        assert_eq!(areas.len(), 4);
    }

    #[test]
    fn editor_metadata_emits_multicolumn_parent_floats_rtl_and_embedded_columns() {
        let src = r#"#set page(width: 300pt, height: 180pt, margin: 20pt, columns: 2)
#set columns(gutter: 12pt)
#set text(font: "Libertinus Serif", size: 10pt)
#place(top, float: true, scope: "parent")[Full Banner]
#place(bottom, float: true, scope: "column")[Col Float]
#for i in range(1, 22) [Paragraph #i with enough text to overflow columns and pages.#if i == 2 [#footnote[Col footnote.]]#parbreak()]
"#;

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
        assert!(doc_on.pages().len() >= 2, "expected multi-page two-column flow");

        for (p, (poff, pon)) in
            doc_off.pages().iter().zip(doc_on.pages().iter()).enumerate()
        {
            let mut sig_off = Vec::new();
            let mut sig_on = Vec::new();
            flatten_visual_signature(&poff.frame, Point::zero(), &mut sig_off);
            flatten_visual_signature(&pon.frame, Point::zero(), &mut sig_on);
            assert_eq!(sig_on, sig_off, "visual drift on page {p}");
        }

        let mut p0_areas = Vec::new();
        collect_flow_area_metas(
            0,
            &doc_on.pages()[0].frame,
            Point::zero(),
            &mut p0_areas,
        );
        assert_eq!(p0_areas[0].meta.kind, FlowAreaKind::Float);
        assert_eq!(p0_areas[0].meta.column_count, 1);
        let p0_cols: Vec<&CapturedFlowArea> = p0_areas
            .iter()
            .filter(|a| a.meta.kind == FlowAreaKind::Column)
            .collect();
        assert_eq!(p0_cols.len(), 2, "expected 2 columns on page 1: {p0_areas:#?}");
        assert_eq!(p0_cols[0].meta.column_index, 0);
        assert_eq!(p0_cols[0].meta.column_count, 2);
        assert_eq!(p0_cols[0].meta.slice_index, 0);
        assert_eq!(p0_cols[1].meta.column_index, 1);
        assert_eq!(p0_cols[1].meta.column_count, 2);
        assert_eq!(p0_cols[1].meta.slice_index, 0);
        assert!(p0_cols[0].origin.x + p0_cols[0].size.x < p0_cols[1].origin.x);
        assert!(
            p0_areas.iter().any(|a| a.meta.kind == FlowAreaKind::FootnoteArea),
            "expected FootnoteArea on page 1: {p0_areas:#?}"
        );
        assert!(
            p0_areas
                .iter()
                .any(|a| a.meta.kind == FlowAreaKind::Float && a.meta.column_count == 2),
            "expected column-scoped float on page 1: {p0_areas:#?}"
        );

        let mut p1_areas = Vec::new();
        collect_flow_area_metas(
            1,
            &doc_on.pages()[1].frame,
            Point::zero(),
            &mut p1_areas,
        );
        let p1_cols: Vec<&CapturedFlowArea> = p1_areas
            .iter()
            .filter(|a| a.meta.kind == FlowAreaKind::Column)
            .collect();
        assert_eq!(p1_cols.len(), 2);
        assert_eq!(p1_cols[0].meta.slice_index, 1);
        assert_eq!(p1_cols[1].meta.slice_index, 1);

        // RTL two-column layout: logical column 0 is emitted first and sits visually on the right.
        let rtl_src = r#"#set page(width: 280pt, height: 160pt, margin: 20pt, columns: 2)
#set text(font: "Libertinus Serif", size: 10pt, dir: rtl)
#for i in range(1, 10) [RTL line #i#parbreak()]
"#;
        let rtl_world =
            FeatureWorld::new(rtl_src, Features::from_iter([Feature::EditorMetadata]));
        let rtl_doc = compile::<PagedDocument>(&rtl_world)
            .output
            .expect("rtl compile succeeds");
        let mut rtl_areas = Vec::new();
        collect_flow_area_metas(
            0,
            &rtl_doc.pages()[0].frame,
            Point::zero(),
            &mut rtl_areas,
        );
        assert_eq!(rtl_areas.len(), 2);
        assert_eq!(rtl_areas[0].meta.column_index, 0);
        assert_eq!(rtl_areas[1].meta.column_index, 1);
        assert!(
            rtl_areas[0].origin.x > rtl_areas[1].origin.x,
            "RTL logical column 0 must be visually to the right of column 1: {rtl_areas:#?}"
        );

        // Embedded `#columns(2)` inside single-column page emits Column areas and
        // preserves empty-frame pagination parity with `Features::none()`.
        let embedded_src = r#"#set page(width: 280pt, height: 160pt, margin: 20pt)
#set text(font: "Libertinus Serif", size: 10pt)
Intro heading
#columns(2)[#for i in range(1, 12) [Col item #i#parbreak()]]
#columns(2)[]
Outro paragraph
"#;
        let emb_off =
            compile::<PagedDocument>(&FeatureWorld::new(embedded_src, Features::none()))
                .output
                .expect("embedded off succeeds");
        let emb_on = compile::<PagedDocument>(&FeatureWorld::new(
            embedded_src,
            Features::from_iter([Feature::EditorMetadata]),
        ))
        .output
        .expect("embedded on succeeds");
        assert_eq!(emb_off.pages().len(), emb_on.pages().len());
        let mut emb_areas = Vec::new();
        for (i, page) in emb_on.pages().iter().enumerate() {
            collect_flow_area_metas(i, &page.frame, Point::zero(), &mut emb_areas);
        }
        assert!(
            emb_areas
                .iter()
                .any(|a| a.page == 0 && a.meta.kind == FlowAreaKind::PageBody)
        );
        assert!(
            emb_areas
                .iter()
                .filter(|a| a.meta.kind == FlowAreaKind::Column)
                .count()
                >= 2
        );

        // Empty FlowAreaMetadata soft frame reports `is_content_empty() == true`.
        let mut empty_col = Frame::soft(Size::new(Abs::pt(100.0), Abs::pt(120.0)));
        empty_col.set_flow_area_meta(FlowAreaMetadata {
            kind: FlowAreaKind::Column,
            column_index: 1,
            column_count: 2,
            slice_index: 0,
        });
        let mut parent = Frame::hard(Size::new(Abs::pt(220.0), Abs::pt(120.0)));
        parent.push_frame(Point::with_x(Abs::pt(120.0)), empty_col);
        assert!(parent.is_content_empty());

        // Nested `#columns(2)` inside `#grid`, inline `#box`, `#block`, and
        // `page.foreground` must NOT leak top-level `Column` FlowArea metadata.
        let nested_src = r#"#set page(
  width: 300pt,
  height: 220pt,
  margin: 20pt,
  foreground: columns(2)[FgA#colbreak()FgB],
)
#set text(font: "Libertinus Serif", size: 10pt)
#grid(columns: (1fr, 1fr), columns(2)[GridL1#colbreak()GridL2], [GridR])
Inline #box(width: 90pt)[#columns(2)[BoxL#colbreak()BoxR]] end.
#block[#columns(2)[BlkL#colbreak()BlkR]]
"#;
        let nested_doc = compile::<PagedDocument>(&FeatureWorld::new(
            nested_src,
            Features::from_iter([Feature::EditorMetadata]),
        ))
        .output
        .expect("nested columns compile succeeds");
        let mut nested_areas = Vec::new();
        collect_flow_area_metas(
            0,
            &nested_doc.pages()[0].frame,
            Point::zero(),
            &mut nested_areas,
        );
        assert_eq!(
            nested_areas.len(),
            1,
            "nested columns in grid/box/block/foreground must not leak FlowAreas: {nested_areas:#?}"
        );
        assert_eq!(nested_areas[0].meta.kind, FlowAreaKind::PageBody);

        // Nested `#columns(2)` inside a multi-column page must also stay flat.
        let nested_in_cols_src = r#"#set page(width: 300pt, height: 180pt, margin: 20pt, columns: 2)
#set text(font: "Libertinus Serif", size: 10pt)
#columns(2)[SubL#colbreak()SubR]
#colbreak()
OuterR
"#;
        let nested_in_cols_doc = compile::<PagedDocument>(&FeatureWorld::new(
            nested_in_cols_src,
            Features::from_iter([Feature::EditorMetadata]),
        ))
        .output
        .expect("nested in columns compile succeeds");
        let mut nested_in_cols_areas = Vec::new();
        collect_flow_area_metas(
            0,
            &nested_in_cols_doc.pages()[0].frame,
            Point::zero(),
            &mut nested_in_cols_areas,
        );
        assert_eq!(
            nested_in_cols_areas.len(),
            2,
            "columns nested inside a column must not leak extra Column FlowAreas: {nested_in_cols_areas:#?}"
        );
        assert!(
            nested_in_cols_areas
                .iter()
                .all(|a| a.meta.kind == FlowAreaKind::Column)
        );
    }
}

#[cfg(test)]
mod counter_projection_tests {
    use std::collections::HashMap;
    use std::num::NonZeroUsize;

    use super::*;
    use typst_html::HtmlDocument;
    use typst_layout::PagedDocument;
    use typst_library::diag::FileResult;
    use typst_library::foundations::{
        Bytes, Datetime, Duration, NativeElement, Selector, Value,
    };
    use typst_library::introspection::{
        Counter, CounterUpdate, EmptyIntrospector, Introspector, MetadataElem,
    };
    use typst_library::layout::{Frame, FrameItem};
    use typst_library::model::FootnoteElem;
    use typst_library::text::{Font, FontBook};
    use typst_syntax::{RootedPath, Source, VirtualPath, VirtualRoot};
    use typst_utils::{LazyHash, NonZeroExt};

    struct MultiFileWorld {
        library: LazyHash<Library>,
        book: LazyHash<FontBook>,
        fonts: Vec<Font>,
        main: FileId,
        sources: HashMap<FileId, Source>,
    }

    impl MultiFileWorld {
        fn new(files: &[(&str, &str)], features: Features) -> Self {
            let library = Library::builder().with_features(features).build();
            let fonts: Vec<Font> = typst_assets::fonts()
                .flat_map(|data| Font::iter(Bytes::new(data)))
                .collect();
            let book = FontBook::from_fonts(&fonts);
            let mut sources = HashMap::new();
            let mut main = None;
            for (path, text) in files {
                let id = Self::file_id(path);
                if *path == "main.typ" {
                    main = Some(id);
                }
                sources.insert(id, Source::new(id, (*text).into()));
            }
            Self {
                library: LazyHash::new(library),
                book: LazyHash::new(book),
                fonts,
                main: main.expect("main.typ must be provided"),
                sources,
            }
        }

        fn file_id(path: &str) -> FileId {
            FileId::new(RootedPath::new(
                VirtualRoot::Project,
                VirtualPath::new(path).unwrap(),
            ))
        }

        fn set_source(&mut self, path: &str, text: &str) {
            let id = Self::file_id(path);
            let source = self.sources.get_mut(&id).expect("source exists");
            source.replace(text);
        }

        fn edit_source(&mut self, path: &str, needle: &str, replacement: &str) {
            let id = Self::file_id(path);
            let source = self.sources.get_mut(&id).expect("source exists");
            let start = source
                .text()
                .find(needle)
                .unwrap_or_else(|| panic!("needle `{needle}` not found in `{path}`"));
            source.edit(start..start + needle.len(), replacement);
        }
    }

    impl World for MultiFileWorld {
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
            self.sources
                .get(&id)
                .cloned()
                .ok_or_else(|| FileError::NotFound(id.vpath().get_without_slash().into()))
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

    /// Returns the heap pointer of `LayoutedPage.inner` (tagged with
    /// `FlowAreaKind::PageBody` under `Feature::EditorMetadata` so
    /// `pages::finalize` never inlines it). When `layout_page_run_impl` hits
    /// the `comemo` cache, `LayoutedPage.inner` is `Arc`-cloned directly from
    /// the cached entry, so its items slice pointer stays identical across
    /// compiles; a cache miss allocates a fresh `Vec` at a different address.
    fn page_inner_items_ptr(
        page_frame: &Frame,
    ) -> *const (typst_library::layout::Point, FrameItem) {
        page_frame
            .items()
            .find_map(|(_, item)| match item {
                FrameItem::Group(group)
                    if group.frame.flow_area_meta().is_some_and(|m| {
                        m.kind == typst_library::layout::FlowAreaKind::PageBody
                    }) =>
                {
                    Some(group.frame.items().as_slice().as_ptr())
                }
                _ => None,
            })
            .expect("page must contain uninlined PageBody inner frame")
    }

    fn collect_text(frame: &Frame, out: &mut String) {
        for (_, item) in frame.items() {
            match item {
                FrameItem::Text(text) => out.push_str(&text.text),
                FrameItem::Group(group) => collect_text(&group.frame, out),
                _ => {}
            }
        }
    }

    fn collect_footnote_area_text(frame: &Frame, out: &mut String) {
        if frame
            .flow_area_meta()
            .is_some_and(|m| m.kind == typst_library::layout::FlowAreaKind::FootnoteArea)
        {
            collect_text(frame, out);
            return;
        }
        for (_, item) in frame.items() {
            if let FrameItem::Group(group) = item {
                collect_footnote_area_text(&group.frame, out);
            }
        }
    }

    fn query_metadata_strings(doc: &PagedDocument) -> Vec<String> {
        doc.introspector()
            .query(&MetadataElem::ELEM.select())
            .into_iter()
            .filter_map(|c| c.to_packed::<MetadataElem>().cloned())
            .filter_map(|m| match m.value {
                Value::Str(ref s) => Some(s.to_string()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn footnote_body_edit_preserves_other_page_run_comemo_cache_and_per_page_numbering() {
        let main = r#"#set page(
  width: 260pt,
  height: 240pt,
  margin: (top: 36pt, bottom: 28pt, x: 24pt),
  header: [Header #counter(footnote).update(0)],
)
#set text(font: "Libertinus Serif", size: 10pt)
#set footnote(numbering: n => "[" + str(n) + "]")
#include "ch1.typ"
#pagebreak()
#include "ch2.typ"
#pagebreak()
#include "ch3.typ"
"#;
        let ch1_v1 = r#"= Chapter 1
First body#[#set footnote(numbering: _ => "");#footnote[Funding note unnumbered.]#counter(footnote).update(0)]
Alpha#footnote[Original ch1 footnote one.] <fn-ref-target>
Beta#footnote[Original ch1 footnote two.]
Ref#footnote(<fn-ref-target>)
#context metadata("ch1:" + str(counter(footnote).get().first()))
"#;
        let ch2 = r#"= Chapter 2
Gamma#footnote[Chapter 2 footnote one.]
Delta#footnote[Chapter 2 footnote two.]
#context metadata("ch2:" + str(counter(footnote).get().first()))
"#;
        let ch3 = r#"= Chapter 3
Silent#[#set footnote(numbering: _ => "");#footnote[Unnumbered ch3 note without reset.]]
Epsilon#footnote[Chapter 3 footnote after unnumbered.]
#context metadata("ch3:" + str(counter(footnote).get().first()))
"#;

        let mut world = MultiFileWorld::new(
            &[
                ("main.typ", main),
                ("ch1.typ", ch1_v1),
                ("ch2.typ", ch2),
                ("ch3.typ", ch3),
            ],
            Features::from_iter([Feature::EditorMetadata]),
        );

        let warned1 = compile::<PagedDocument>(&world);
        assert!(warned1.warnings.is_empty(), "v1 warnings: {:?}", warned1.warnings);
        let doc1 = warned1.output.expect("v1 compiles");
        assert_eq!(doc1.pages().len(), 3);
        assert_eq!(
            query_metadata_strings(&doc1),
            vec!["ch1:2", "ch2:2", "ch3:2"],
            "per-page reset, unnumbered funding footnote (with & without reset), and ref footnote must yield exact counts"
        );

        let p1_ptr_v1 = page_inner_items_ptr(&doc1.pages()[0].frame);
        let p2_ptr_v1 = page_inner_items_ptr(&doc1.pages()[1].frame);
        let p3_ptr_v1 = page_inner_items_ptr(&doc1.pages()[2].frame);

        // Edit ONLY the body text of a footnote in Chapter 1.
        let ch1_v2 =
            ch1_v1.replace("Original ch1 footnote one.", "Edited ch1 footnote one!");
        world.set_source("ch1.typ", &ch1_v2);

        let warned2 = compile::<PagedDocument>(&world);
        assert!(warned2.warnings.is_empty(), "v2 warnings: {:?}", warned2.warnings);
        let doc2 = warned2.output.expect("v2 compiles");
        assert_eq!(doc2.pages().len(), 3);

        let p1_ptr_v2 = page_inner_items_ptr(&doc2.pages()[0].frame);
        let p2_ptr_v2 = page_inner_items_ptr(&doc2.pages()[1].frame);
        let p3_ptr_v2 = page_inner_items_ptr(&doc2.pages()[2].frame);

        assert!(
            !std::ptr::eq(p1_ptr_v1, p1_ptr_v2),
            "Chapter 1 must re-layout after its footnote body changes"
        );
        assert!(
            std::ptr::eq(p2_ptr_v1, p2_ptr_v2),
            "Chapter 2 layout_page_run must hit comemo cache when only Chapter 1 footnote body changes"
        );
        assert!(
            std::ptr::eq(p3_ptr_v1, p3_ptr_v2),
            "Chapter 3 layout_page_run must hit comemo cache when only Chapter 1 footnote body changes"
        );

        // Verify every individual footnote callout and exact bottom FootnoteArea
        // entry text (proving unnumbered entries emit no stray marker prefix) on
        // all 3 pages.
        let mut p1_text = String::new();
        collect_text(&doc2.pages()[0].frame, &mut p1_text);
        assert!(
            p1_text.contains("First body")
                && !p1_text.contains("First body[")
                && p1_text.contains("Alpha[1]")
                && p1_text.contains("Beta[2]")
                && p1_text.contains("Ref[1]")
                && !p1_text.contains("[0]")
                && !p1_text.contains("[3]"),
            "page 1 per-footnote markers mismatch: {p1_text}"
        );
        let mut p1_fn_area = String::new();
        collect_footnote_area_text(&doc2.pages()[0].frame, &mut p1_fn_area);
        assert_eq!(
            p1_fn_area,
            "Funding note unnumbered.[1]Edited ch1 footnote one![2]Original ch1 footnote two.",
            "page 1 FootnoteArea entries must match exact labels (unnumbered funding + [1] + [2])"
        );

        let mut p2_text = String::new();
        collect_text(&doc2.pages()[1].frame, &mut p2_text);
        assert!(
            p2_text.contains("Gamma[1]")
                && p2_text.contains("Delta[2]")
                && !p2_text.contains("[3]"),
            "page 2 per-footnote markers mismatch: {p2_text}"
        );
        let mut p2_fn_area = String::new();
        collect_footnote_area_text(&doc2.pages()[1].frame, &mut p2_fn_area);
        assert_eq!(
            p2_fn_area, "[1]Chapter 2 footnote one.[2]Chapter 2 footnote two.",
            "page 2 FootnoteArea entries must reset per page to [1] and [2]"
        );

        let mut p3_text = String::new();
        collect_text(&doc2.pages()[2].frame, &mut p3_text);
        assert!(
            p3_text.contains("Silent")
                && !p3_text.contains("Silent[")
                && !p3_text.contains("[1]")
                && p3_text.contains("Epsilon[2]"),
            "page 3 unnumbered-without-reset & stepped footnote markers mismatch: {p3_text}"
        );
        let mut p3_fn_area = String::new();
        collect_footnote_area_text(&doc2.pages()[2].frame, &mut p3_fn_area);
        assert_eq!(
            p3_fn_area,
            "Unnumbered ch3 note without reset.[2]Chapter 3 footnote after unnumbered.",
            "page 3 FootnoteArea entries must have no prefix on unnumbered entry and [2] on next"
        );

        assert_eq!(query_metadata_strings(&doc2), vec!["ch1:2", "ch2:2", "ch3:2"]);
    }

    #[test]
    fn continuous_footnote_counter_caches_body_edits_and_invalidates_structural_changes()
    {
        let main = r#"#set page(width: 260pt, height: 220pt, margin: 24pt)
#set text(font: "Libertinus Serif", size: 10pt)
#include "ch1.typ"
#pagebreak()
#include "ch2.typ"
"#;
        let ch1_v1 = r#"= Ch1
One#footnote[First body.] <fn1>
Two#footnote[Second body.]
"#;
        let ch2 = r#"= Ch2
Three#footnote[Third body.]
#context metadata("ch2-fn:" + str(counter(footnote).get().first()))
"#;

        let mut world = MultiFileWorld::new(
            &[("main.typ", main), ("ch1.typ", ch1_v1), ("ch2.typ", ch2)],
            Features::from_iter([Feature::EditorMetadata]),
        );

        let doc1 = compile::<PagedDocument>(&world).output.expect("v1 compiles");
        assert_eq!(query_metadata_strings(&doc1), vec!["ch2-fn:3"]);
        let p2_v1 = page_inner_items_ptr(&doc1.pages()[1].frame);

        // 1. Body-only edit in ch1 keeps ch2 cached.
        world.set_source(
            "ch1.typ",
            r#"= Ch1
One#footnote[First body revised.] <fn1>
Two#footnote[Second body.]
"#,
        );
        let doc2 = compile::<PagedDocument>(&world).output.expect("v2 compiles");
        assert_eq!(query_metadata_strings(&doc2), vec!["ch2-fn:3"]);
        assert!(
            std::ptr::eq(p2_v1, page_inner_items_ptr(&doc2.pages()[1].frame)),
            "continuous footnote body edit in ch1 must not invalidate ch2"
        );

        // 2. Converting the second footnote into a reference `<fn1>` changes
        // `FootnoteElem::update()` from `Some(Step(1))` to `None`, so ch2 MUST
        // invalidate and renumber from 3 to 2.
        world.set_source(
            "ch1.typ",
            r#"= Ch1
One#footnote[First body revised.] <fn1>
Two#footnote(<fn1>)
"#,
        );
        let doc3 = compile::<PagedDocument>(&world).output.expect("v3 compiles");
        assert_eq!(query_metadata_strings(&doc3), vec!["ch2-fn:2"]);
        let p2_v3 = page_inner_items_ptr(&doc3.pages()[1].frame);
        assert!(
            !std::ptr::eq(p2_v1, p2_v3),
            "switching a footnote from content to reference must invalidate ch2"
        );

        // 3. Adding a manual `counter(footnote).update(10)` in ch1 must
        // invalidate ch2 and advance it to 11.
        world.set_source(
            "ch1.typ",
            r#"= Ch1
One#footnote[First body revised.] <fn1>
#counter(footnote).update(10)
"#,
        );
        let doc4 = compile::<PagedDocument>(&world).output.expect("v4 compiles");
        assert_eq!(query_metadata_strings(&doc4), vec!["ch2-fn:11"]);
        assert!(
            !std::ptr::eq(p2_v3, page_inner_items_ptr(&doc4.pages()[1].frame)),
            "adding counter(footnote).update(10) must invalidate ch2"
        );
    }

    #[test]
    fn single_file_incremental_source_edit_preserves_later_page_run_cache() {
        let src = r#"#set page(width: 240pt, height: 200pt, margin: 20pt)
#set text(font: "Libertinus Serif", size: 10pt)
Ch1#footnote[Single file fn1.]
#pagebreak()
Ch2#footnote[Single file fn2.]
#context metadata("fn:" + str(counter(footnote).get().first()))
"#;
        let mut world = MultiFileWorld::new(
            &[("main.typ", src)],
            Features::from_iter([Feature::EditorMetadata]),
        );
        let doc1 = compile::<PagedDocument>(&world).output.expect("v1 compiles");
        let p2_v1 = page_inner_items_ptr(&doc1.pages()[1].frame);
        assert_eq!(query_metadata_strings(&doc1), vec!["fn:2"]);

        world.edit_source("main.typ", "Single file fn1.", "Single file fn1 edited!");
        let doc2 = compile::<PagedDocument>(&world).output.expect("v2 compiles");
        assert_eq!(query_metadata_strings(&doc2), vec!["fn:2"]);
        assert!(
            std::ptr::eq(p2_v1, page_inner_items_ptr(&doc2.pages()[1].frame)),
            "single-file Source::edit inside ch1 footnote body must keep ch2 cached"
        );
    }

    #[test]
    fn counter_projection_covers_heading_figure_equation_page_label_and_custom_counters()
    {
        let main = r#"#set page(width: 300pt, height: 600pt, margin: 24pt)
#set text(font: "Libertinus Serif", size: 10pt)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#include "ch1.typ"
#pagebreak()
#include "ch2.typ"
"#;
        let ch1_v1 = r#"= Heading One
== Sub Heading One
#heading(numbering: none)[Unnumbered Heading]
#figure(rect(width: 20pt, height: 10pt), kind: image, supplement: [Fig], caption: [Image cap v1])
#figure(table(columns: 1, [Cell v1]), kind: table, supplement: [Tbl], caption: [Table cap v1])
#figure(rect(width: 10pt, height: 10pt), kind: image, supplement: [Fig], numbering: none)
$ a + b = c $
$x + y$
#math.equation(block: true, numbering: none)[$ z = 1 $]
#footnote[Ch1 fn v1]
#counter("custom").step()
#counter("custom").update(n => n + 4)
#metadata("tag-a") <custom-tag>
"#;
        let ch2 = r#"#counter(page).update(10)
= Heading Two
#figure(rect(width: 20pt, height: 10pt), kind: image, supplement: [Fig], caption: [Ch2 img])
#figure(table(columns: 1, [Ch2 cell]), kind: table, supplement: [Tbl], caption: [Ch2 tbl])
$ e = m c^2 $
#footnote[Ch2 fn]
#counter("custom").step(level: 2)
#metadata("tag-b") <custom-tag>
#context {
  let h = counter(heading).get()
  let fig_all = counter(figure).get()
  let fig_img = counter(figure.where(kind: image)).get()
  let fig_tbl = counter(figure.where(kind: table)).get()
  let eq = counter(math.equation).get()
  let fn_c = counter(footnote).get()
  let pg = counter(page).get()
  let pg_both = counter(page).display("1/1", both: true)
  let custom = counter("custom").get()
  let custom_final = counter("custom").final()
  let tag_c = counter(<custom-tag>).get()
  metadata(
    "h=" + repr(h)
    + ";fig=" + repr(fig_all)
    + ";img=" + repr(fig_img)
    + ";tbl=" + repr(fig_tbl)
    + ";eq=" + repr(eq)
    + ";fn=" + repr(fn_c)
    + ";pg=" + repr(pg)
    + ";pgb=" + pg_both
    + ";cust=" + repr(custom)
    + ";custf=" + repr(custom_final)
    + ";tag=" + repr(tag_c)
  )
}
"#;

        let mut world = MultiFileWorld::new(
            &[("main.typ", main), ("ch1.typ", ch1_v1), ("ch2.typ", ch2)],
            Features::from_iter([Feature::EditorMetadata]),
        );
        let warned1 = compile::<PagedDocument>(&world);
        assert!(warned1.warnings.is_empty(), "v1 warnings: {:?}", warned1.warnings);
        let doc1 = warned1.output.expect("v1 compiles");
        assert_eq!(doc1.pages().len(), 2, "ch1 and ch2 should each occupy 1 page");
        let expected_v1 = "h=(2,);fig=(4,);img=(2,);tbl=(2,);eq=(2,);fn=(2,);pg=(10,);pgb=10/10;cust=(5, 1);custf=(5, 1);tag=(2,)";
        let meta1 = query_metadata_strings(&doc1);
        assert!(
            meta1.iter().any(|s| s == expected_v1),
            "unexpected v1 counter snapshot: {meta1:?}"
        );
        let p2_v1 = page_inner_items_ptr(&doc1.pages()[1].frame);

        // Edit ONLY the bodies/captions of heading, figure, equation, and
        // footnote in ch1 via incremental `Source::edit` (preserving the
        // `n => n + 4` closure's AST span). Chapter 2's layout_page_run MUST
        // stay cached!
        world.edit_source("ch1.typ", "Heading One", "Heading One Revised");
        world.edit_source("ch1.typ", "Sub Heading One", "Sub Heading One Revised");
        world.edit_source("ch1.typ", "Image cap v1", "Image cap v2");
        world.edit_source("ch1.typ", "Cell v1", "Cell v2");
        world.edit_source("ch1.typ", "a + b = c", "a + b = d");
        world.edit_source("ch1.typ", "Ch1 fn v1", "Ch1 fn v2");

        let warned2 = compile::<PagedDocument>(&world);
        assert!(warned2.warnings.is_empty(), "v2 warnings: {:?}", warned2.warnings);
        let doc2 = warned2.output.expect("v2 compiles");
        let meta2 = query_metadata_strings(&doc2);
        assert!(
            meta2.iter().any(|s| s == expected_v1),
            "v2 counter snapshot drifted: {meta2:?}"
        );
        assert!(
            std::ptr::eq(p2_v1, page_inner_items_ptr(&doc2.pages()[1].frame)),
            "editing heading/figure/equation/footnote bodies in ch1 must preserve ch2 comemo cache"
        );

        // Now change structural counting semantics in ch1 (unnumber Heading One,
        // number the unnumbered image figure, number the unnumbered equation,
        // and change custom counter closure). Ch2 MUST invalidate and update.
        world.edit_source(
            "ch1.typ",
            "= Heading One Revised",
            "#heading(numbering: none)[Heading One Revised]",
        );
        world.edit_source(
            "ch1.typ",
            "#figure(rect(width: 10pt, height: 10pt), kind: image, supplement: [Fig], numbering: none)",
            "#figure(rect(width: 10pt, height: 10pt), kind: image, supplement: [Fig])",
        );
        world.edit_source(
            "ch1.typ",
            "#math.equation(block: true, numbering: none)[$ z = 1 $]",
            "#math.equation(block: true)[$ z = 1 $]",
        );
        world.edit_source("ch1.typ", "n => n + 4", "n => n + 9");

        let warned3 = compile::<PagedDocument>(&world);
        assert!(warned3.warnings.is_empty(), "v3 warnings: {:?}", warned3.warnings);
        let doc3 = warned3.output.expect("v3 compiles");
        let expected_v3 = "h=(1,);fig=(5,);img=(3,);tbl=(2,);eq=(3,);fn=(2,);pg=(10,);pgb=10/10;cust=(10, 1);custf=(10, 1);tag=(2,)";
        let meta3 = query_metadata_strings(&doc3);
        assert!(
            meta3.iter().any(|s| s == expected_v3),
            "v3 counter snapshot mismatch: {meta3:?}"
        );
        assert!(
            !std::ptr::eq(p2_v1, page_inner_items_ptr(&doc3.pages()[1].frame)),
            "structural counting changes in ch1 must invalidate ch2"
        );
    }

    #[test]
    fn empty_and_html_introspectors_project_counter_updates_cleanly() {
        let fn_selector = Counter::of(FootnoteElem::ELEM).select(
            EmptyIntrospector.track(),
            typst_library::introspection::Location::new(0),
        );
        assert!(
            EmptyIntrospector
                .query_counter_updates(&fn_selector, false)
                .is_empty()
        );
        assert!(EmptyIntrospector.query_counter_updates(&fn_selector, true).is_empty());

        let html_v1 = r#"#set heading(numbering: "1.")
= Title
Body#footnote[HTML footnote v1.] <hfn>
Again#footnote(<hfn>)
#counter("c").update(3)
#context [#counter(heading).get() #counter(footnote).get() #counter("c").get() #counter(page).get()]
"#;
        let mut world = MultiFileWorld::new(
            &[("main.typ", html_v1)],
            Features::from_iter([Feature::Html]),
        );
        let doc1 = compile::<HtmlDocument>(&world).output.expect("html v1 compiles");
        let proj1 = doc1.introspector().query_counter_updates(&fn_selector, false);
        assert_eq!(proj1.len(), 2);
        assert_eq!(proj1[0].update, Some(CounterUpdate::Step(NonZeroUsize::ONE)));
        assert_eq!(proj1[0].page, None);
        assert_eq!(proj1[1].update, None);
        assert_eq!(proj1[1].page, None);

        // Editing the HTML footnote body produces an identical projected update list.
        world.set_source(
            "main.typ",
            &html_v1.replace("HTML footnote v1.", "HTML footnote v2!"),
        );
        let doc2 = compile::<HtmlDocument>(&world).output.expect("html v2 compiles");
        let proj2 = doc2.introspector().query_counter_updates(&fn_selector, false);
        assert_eq!(*proj1, *proj2);
        assert_eq!(typst_utils::hash128(&proj1), typst_utils::hash128(&proj2));

        // Page counter query on HTML introspector returns `page: None`.
        let page_sel =
            Selector::Elem(typst_library::introspection::CounterUpdateElem::ELEM, None);
        let page_proj = doc2.introspector().query_counter_updates(&page_sel, true);
        assert!(page_proj.iter().all(|entry| entry.page.is_none()));
    }

    #[test]
    fn paged_counter_updates_with_page_are_not_poisoned_by_custom_page_resolver() {
        let src = r#"#set page(width: 240pt, height: 180pt, margin: 20pt)
Page one
#pagebreak()
#counter(page).update(1)
Page two
"#;
        let world = MultiFileWorld::new(&[("main.typ", src)], Features::none());
        let doc = compile::<PagedDocument>(&world).output.expect("compiles");
        let page_sel =
            Selector::Elem(typst_library::introspection::CounterUpdateElem::ELEM, None);

        // Calling `elements().query_counter_updates_with_page` with a dummy
        // `|_| None` resolver must NOT poison subsequent `PagedIntrospector`
        // queries for the same selector.
        let dummy = doc
            .introspector()
            .elements()
            .query_counter_updates_with_page(&page_sel, |_| None);
        assert_eq!(dummy.len(), 1);
        assert_eq!(dummy[0].page, None);

        let real = doc.introspector().query_counter_updates(&page_sel, true);
        assert_eq!(real.len(), 1);
        assert_eq!(real[0].page, NonZeroUsize::new(2));
    }
}
