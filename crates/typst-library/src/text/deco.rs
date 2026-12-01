use smallvec::{SmallVec, smallvec};

use crate::foundations::{Cast, Content, Smart, elem};
use crate::introspection::{Locatable, Tagged};
use crate::layout::{Abs, Corners, Length, OuterVAlignment, Rel, Sides};
use crate::text::{BottomEdge, BottomEdgeMetric, Lang, TopEdge, TopEdgeMetric};
use crate::visualize::{Color, FixedStroke, Paint, Stroke};

/// Maximum allowed magnitude (in points) for an explicit emphasis mark offset.
/// Keeps mark coordinates safely within finite 32-bit PDF coordinate bounds.
pub const MAX_EMPHASIS_MARK_OFFSET_PT: f64 = 1e6;

/// Underlines text.
///
/// = Example <example>
/// ```example
/// This is #underline[important].
/// ```
#[elem(Locatable, Tagged)]
pub struct UnderlineElem {
    /// How to @stroke[stroke] the line.
    ///
    /// If set to `{auto}`, takes on the text's color and a thickness defined in
    /// the current font.
    ///
    /// ```example
    /// Take #underline(
    ///   stroke: 1.5pt + red,
    ///   offset: 2pt,
    ///   [care],
    /// )
    /// ```
    #[fold]
    pub stroke: Smart<Stroke>,

    /// The position of the line relative to the baseline, read from the font
    /// tables if `{auto}`.
    ///
    /// ```example
    /// #underline(offset: 5pt)[
    ///   The Tale Of A Faraway Line I
    /// ]
    /// ```
    pub offset: Smart<Length>,

    /// The amount by which to extend the line beyond (or within if negative)
    /// the content.
    ///
    /// ```example
    /// #align(center,
    ///   underline(extent: 2pt)[Chapter 1]
    /// )
    /// ```
    pub extent: Length,

    /// Whether the line skips sections in which it would collide with the
    /// glyphs.
    ///
    /// ```example
    /// This #underline(evade: true)[is great].
    /// This #underline(evade: false)[is less great].
    /// ```
    #[default(true)]
    pub evade: bool,

    /// Whether the line is placed behind the content it underlines.
    ///
    /// ```example
    /// #set underline(stroke: aqua + 5pt, evade: false)
    /// #underline(background: true)[Fully visible.] \
    /// #underline(background: false)[Partially hidden.]
    /// ```
    #[default(false)]
    pub background: bool,

    /// The content to underline.
    #[required]
    pub body: Content,
}

/// Adds a line over text.
///
/// = Example <example>
/// ```example
/// #overline[A line over text.]
/// ```
#[elem(Locatable, Tagged)]
pub struct OverlineElem {
    /// How to @stroke[stroke] the line.
    ///
    /// If set to `{auto}`, takes on the text's color and a thickness defined in
    /// the current font.
    ///
    /// ```example
    /// #set text(fill: olive)
    /// #overline(
    ///   stroke: green.darken(20%),
    ///   offset: -12pt,
    ///   [The Forest Theme],
    /// )
    /// ```
    #[fold]
    pub stroke: Smart<Stroke>,

    /// The position of the line relative to the baseline. Read from the font
    /// tables if `{auto}`.
    ///
    /// ```example
    /// #overline(offset: -1.2em)[
    ///   The Tale Of A Faraway Line II
    /// ]
    /// ```
    pub offset: Smart<Length>,

    /// The amount by which to extend the line beyond (or within if negative)
    /// the content.
    ///
    /// ```example
    /// #set overline(extent: 4pt)
    /// #set underline(extent: 4pt)
    /// #overline(underline[Typography Today])
    /// ```
    pub extent: Length,

    /// Whether the line skips sections in which it would collide with the
    /// glyphs.
    ///
    /// ```example
    /// #overline(
    ///   evade: false,
    ///   offset: -7.5pt,
    ///   stroke: 1pt,
    ///   extent: 3pt,
    ///   [Temple],
    /// )
    /// ```
    #[default(true)]
    pub evade: bool,

    /// Whether the line is placed behind the content it overlines.
    ///
    /// ```example
    /// #set overline(stroke: aqua + 5pt)
    /// #overline(background: true)[Fully visible.] \
    /// #overline(background: false)[Partially hidden.]
    /// ```
    #[default(false)]
    pub background: bool,

    /// The content to add a line over.
    #[required]
    pub body: Content,
}

/// Strikes through text.
///
/// = Example <example>
/// ```example
/// This is #strike[not] relevant.
/// ```
#[elem(title = "Strikethrough", Locatable, Tagged)]
pub struct StrikeElem {
    /// How to @stroke[stroke] the line.
    ///
    /// If set to `{auto}`, takes on the text's color and a thickness defined in
    /// the current font.
    ///
    /// _Note:_ Please don't use this for real redaction as you can still copy
    /// paste the text.
    ///
    /// ```example
    /// This is #strike(stroke: 1.5pt + red)[very stricken through]. \
    /// This is #strike(stroke: 10pt)[redacted].
    /// ```
    #[fold]
    pub stroke: Smart<Stroke>,

    /// The position of the line relative to the baseline. Read from the font
    /// tables if `{auto}`.
    ///
    /// This is useful if you are unhappy with the offset your font provides.
    ///
    /// ```example
    /// #set text(font: "Inria Serif")
    /// This is #strike(offset: auto)[low-ish]. \
    /// This is #strike(offset: -3.5pt)[on-top].
    /// ```
    pub offset: Smart<Length>,

    /// The amount by which to extend the line beyond (or within if negative)
    /// the content.
    ///
    /// ```example
    /// This #strike(extent: -2pt)[skips] parts of the word.
    /// This #strike(extent: 2pt)[extends] beyond the word.
    /// ```
    pub extent: Length,

    /// Whether the line is placed behind the content.
    ///
    /// ```example
    /// #set strike(stroke: red + 2pt)
    /// #strike(background: true)[This is behind.] \
    /// #strike(background: false)[This is in front.]
    /// ```
    #[default(false)]
    pub background: bool,

    /// The content to strike through.
    #[required]
    pub body: Content,
}

/// Highlights text with a background color.
///
/// = Example <example>
/// ```example
/// This is #highlight[important].
/// ```
#[elem(Locatable, Tagged)]
pub struct HighlightElem {
    /// The color to highlight the text with.
    ///
    /// ```example
    /// This is #highlight(
    ///   fill: blue
    /// )[highlighted with blue].
    /// ```
    #[default(Some(Color::from_u8(0xFF, 0xFD, 0x11, 0xA1).into()))]
    pub fill: Option<Paint>,

    /// The highlight's border color. See the
    /// @rect.stroke[rectangle's documentation] for more details.
    ///
    /// ```example
    /// This is a #highlight(
    ///   stroke: fuchsia
    /// )[stroked highlighting].
    /// ```
    #[fold]
    pub stroke: Sides<Option<Option<Stroke>>>,

    /// The top end of the background rectangle.
    ///
    /// ```example
    /// #set highlight(top-edge: "ascender")
    /// #highlight[a] #highlight[aib]
    ///
    /// #set highlight(top-edge: "x-height")
    /// #highlight[a] #highlight[aib]
    /// ```
    #[default(TopEdge::Metric(TopEdgeMetric::Ascender))]
    pub top_edge: TopEdge,

    /// The bottom end of the background rectangle.
    ///
    /// ```example
    /// #set highlight(bottom-edge: "descender")
    /// #highlight[a] #highlight[ap]
    ///
    /// #set highlight(bottom-edge: "baseline")
    /// #highlight[a] #highlight[ap]
    /// ```
    #[default(BottomEdge::Metric(BottomEdgeMetric::Descender))]
    pub bottom_edge: BottomEdge,

    /// The amount by which to extend the background to the sides beyond (or
    /// within if negative) the content.
    ///
    /// ```example
    /// A long #highlight(extent: 4pt)[background].
    /// ```
    pub extent: Length,

    /// How much to round the highlight's corners. See the
    /// @rect.radius[rectangle's documentation] for more details.
    ///
    /// ```example
    /// Listen #highlight(
    ///   radius: 5pt, extent: 2pt
    /// )[carefully], it will be on the test.
    /// ```
    #[fold]
    pub radius: Corners<Option<Rel<Length>>>,

    /// The content that should be highlighted.
    #[required]
    pub body: Content,
}

/// Adds emphasis marks (such as Chinese emphasis dots or Japanese sesame
/// marks) beside each letter, digit, or ideograph in text.
///
/// = Example <example>
/// ```example
/// #set text(lang: "zh")
/// 这是#emphasis-mark[重点]内容。
/// ```
#[elem(Locatable)]
pub struct EmphasisMarkElem {
    /// The style of the emphasis mark.
    ///
    /// - `{auto}` selects `"sesame"` for Japanese (`ja`) and `"dot"` for
    ///   Chinese (`zh`) and other languages.
    /// - `{none}` suppresses inherited emphasis marks on the wrapped content.
    pub style: Smart<Option<EmphasisMarkStyle>>,

    /// Where to place the emphasis mark relative to horizontal text.
    ///
    /// - `{auto}` places marks at `bottom` for Chinese (`zh`) and `top` for
    ///   other languages.
    pub position: Smart<OuterVAlignment>,

    /// The vertical position of the mark's center relative to the baseline.
    ///
    /// Positive values move downward and negative values move upward. If set
    /// to `{auto}`, places the mark below (or above) the text and
    /// automatically clears active underlines on the same visual line when
    /// positioned at `bottom` (following W3C CLREQ line-first, dot-below
    /// stacking).
    pub offset: Smart<Length>,

    /// How to color the emphasis mark.
    ///
    /// If set to `{auto}`, inherits the text's fill color.
    pub fill: Smart<Paint>,

    /// The content to emphasize with marks.
    #[required]
    pub body: Content,
}

/// The visual style of a text emphasis mark.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Cast)]
pub enum EmphasisMarkStyle {
    /// A filled dot (standard Chinese GB/T 15834 emphasis dot).
    Dot,
    /// A hollow dot.
    OpenDot,
    /// A filled circle.
    Circle,
    /// A hollow circle.
    OpenCircle,
    /// A filled sesame dot (standard Japanese emphasis mark).
    Sesame,
    /// A hollow sesame dot.
    OpenSesame,
}

impl EmphasisMarkStyle {
    /// Resolves the default emphasis mark style for `lang`.
    pub const fn default_for(lang: Lang) -> Self {
        match lang {
            Lang::JAPANESE => Self::Sesame,
            _ => Self::Dot,
        }
    }

    /// Resolves the default emphasis mark position for `lang`.
    pub const fn default_position_for(lang: Lang) -> OuterVAlignment {
        match lang {
            Lang::CHINESE => OuterVAlignment::Bottom,
            _ => OuterVAlignment::Top,
        }
    }

    /// Returns the CSS `text-emphasis-style` keyword for this style.
    pub const fn to_css(self) -> &'static str {
        match self {
            Self::Dot => "filled dot",
            Self::OpenDot => "open dot",
            Self::Circle => "filled circle",
            Self::OpenCircle => "open circle",
            Self::Sesame => "filled sesame",
            Self::OpenSesame => "open sesame",
        }
    }
}

/// A text decoration.
///
/// Can be positioned over, under, or on top of text, highlight the text with
/// a background, or attach per-character emphasis marks.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct Decoration {
    pub line: DecoLine,
    pub extent: Abs,
}

impl Decoration {
    /// Returns a decoration entry that suppresses inherited emphasis marks on
    /// enclosed text (for example inside inline math or footnote markers).
    pub const fn suppress_emphasis_mark() -> Self {
        Self {
            line: DecoLine::EmphasisMark {
                style: Smart::Custom(None),
                position: Smart::Auto,
                offset: Smart::Auto,
                fill: Smart::Auto,
            },
            extent: Abs::zero(),
        }
    }

    /// Whether this decoration entry only suppresses inherited emphasis marks
    /// without painting anything itself.
    pub const fn is_emphasis_suppression(&self) -> bool {
        matches!(self.line, DecoLine::EmphasisMark { style: Smart::Custom(None), .. })
    }

    /// Wraps this decoration in a single-element list for `TextElem::deco`.
    pub fn into_single_list(self) -> SmallVec<[Self; 1]> {
        smallvec![self]
    }
}

/// A resolved active emphasis mark on one vertical side (`top` or `bottom`).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ResolvedEmphasisMark<'a> {
    pub style: EmphasisMarkStyle,
    pub offset: Smart<Abs>,
    pub fill: &'a Smart<Paint>,
}

/// Active emphasis marks resolved across a `TextElem::deco` chain.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ResolvedEmphasisMarks<'a> {
    pub top: Option<ResolvedEmphasisMark<'a>>,
    pub bottom: Option<ResolvedEmphasisMark<'a>>,
    /// The side most recently set (used by single-slot targets such as HTML/CSS).
    pub latest_side: Option<OuterVAlignment>,
}

impl<'a> ResolvedEmphasisMarks<'a> {
    /// Returns the primary active mark for single-slot targets (such as CSS
    /// `text-emphasis`), preferring the most recently configured active side.
    pub fn primary(self) -> Option<(OuterVAlignment, ResolvedEmphasisMark<'a>)> {
        match (self.latest_side, self.top, self.bottom) {
            (Some(OuterVAlignment::Top), Some(mark), _) => {
                Some((OuterVAlignment::Top, mark))
            }
            (Some(OuterVAlignment::Bottom), _, Some(mark)) => {
                Some((OuterVAlignment::Bottom, mark))
            }
            (_, _, Some(mark)) => Some((OuterVAlignment::Bottom, mark)),
            (_, Some(mark), _) => Some((OuterVAlignment::Top, mark)),
            (_, None, None) => None,
        }
    }
}

/// Resolves active top and bottom emphasis marks from `decos` for `lang`,
/// applying innermost-wins overrides and per-side or full `style: none`
/// suppression.
pub fn resolve_active_emphasis_marks<'a>(
    decos: &'a [Decoration],
    lang: Lang,
) -> ResolvedEmphasisMarks<'a> {
    let mut top: Option<ResolvedEmphasisMark<'a>> = None;
    let mut bottom: Option<ResolvedEmphasisMark<'a>> = None;
    let mut latest_side: Option<OuterVAlignment> = None;

    for deco in decos {
        let DecoLine::EmphasisMark { style, position, offset, fill } = &deco.line else {
            continue;
        };
        match style {
            Smart::Custom(None) => match position {
                Smart::Auto => {
                    top = None;
                    bottom = None;
                    latest_side = None;
                }
                Smart::Custom(OuterVAlignment::Top) => {
                    top = None;
                    if latest_side == Some(OuterVAlignment::Top) {
                        latest_side = bottom.map(|_| OuterVAlignment::Bottom);
                    }
                }
                Smart::Custom(OuterVAlignment::Bottom) => {
                    bottom = None;
                    if latest_side == Some(OuterVAlignment::Bottom) {
                        latest_side = top.map(|_| OuterVAlignment::Top);
                    }
                }
            },
            Smart::Auto | Smart::Custom(Some(_)) => {
                let resolved_style = match style {
                    Smart::Custom(Some(s)) => *s,
                    Smart::Auto => EmphasisMarkStyle::default_for(lang),
                    Smart::Custom(None) => unreachable!(),
                };
                let resolved_pos = position
                    .unwrap_or_else(|| EmphasisMarkStyle::default_position_for(lang));
                let mark =
                    ResolvedEmphasisMark { style: resolved_style, offset: *offset, fill };
                match resolved_pos {
                    OuterVAlignment::Top => {
                        top = Some(mark);
                        latest_side = Some(OuterVAlignment::Top);
                    }
                    OuterVAlignment::Bottom => {
                        bottom = Some(mark);
                        latest_side = Some(OuterVAlignment::Bottom);
                    }
                }
            }
        }
    }

    ResolvedEmphasisMarks { top, bottom, latest_side }
}

/// A kind of decorative line or text emphasis mark.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
#[allow(clippy::large_enum_variant)]
pub enum DecoLine {
    Underline {
        stroke: Stroke<Abs>,
        offset: Smart<Abs>,
        evade: bool,
        background: bool,
    },
    Strikethrough {
        stroke: Stroke<Abs>,
        offset: Smart<Abs>,
        background: bool,
    },
    Overline {
        stroke: Stroke<Abs>,
        offset: Smart<Abs>,
        evade: bool,
        background: bool,
    },
    Highlight {
        fill: Option<Paint>,
        stroke: Sides<Option<FixedStroke>>,
        top_edge: TopEdge,
        bottom_edge: BottomEdge,
        radius: Corners<Rel<Abs>>,
    },
    EmphasisMark {
        style: Smart<Option<EmphasisMarkStyle>>,
        position: Smart<OuterVAlignment>,
        offset: Smart<Abs>,
        fill: Smart<Paint>,
    },
}
