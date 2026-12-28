use std::{iter::Peekable, ops::Range, sync::LazyLock};

use auto_enums::auto_enum;
use icu_properties::{props::SentenceBreak, CodePointMapData};
use icu_segmenter::{
    options::{SentenceBreakInvariantOptions, WordBreakInvariantOptions},
    GraphemeClusterSegmenter, GraphemeClusterSegmenterBorrowed, SentenceSegmenter,
    SentenceSegmenterBorrowed, WordSegmenter, WordSegmenterBorrowed,
};
use itertools::Itertools;
use strum::EnumIter;

pub const GRAPHEME_SEGMENTER: GraphemeClusterSegmenterBorrowed<'static> =
    GraphemeClusterSegmenter::new();
static WORD_SEGMENTER: LazyLock<WordSegmenterBorrowed<'static>> =
    LazyLock::new(|| WordSegmenter::new_dictionary(WordBreakInvariantOptions::default()));
static SENTENCE_SEGMENTER: LazyLock<SentenceSegmenterBorrowed<'static>> =
    LazyLock::new(|| SentenceSegmenter::new(SentenceBreakInvariantOptions::default()));

/// The first sentence of the last suffix probed, in absolute byte offsets.
#[derive(Debug, Default)]
pub(super) struct SentenceProbe {
    range: Range<usize>,
}

impl SentenceProbe {
    #[cfg(test)]
    pub(super) fn first<'text>(&mut self, text: &'text str, offset: usize) -> Option<&'text str> {
        self.first_within(text, offset, usize::MAX)
            .map(|(sentence, _)| sentence)
    }

    /// First sentence of `text[offset..]`. On a miss, segment at most about
    /// `window` bytes: a run without a sentence boundary (such as a long run of
    /// punctuation) would otherwise be segmented to its end for every chunk.
    /// Returns `true` with a prefix of the first sentence when the sentence
    /// reaches the window. A prefix is not cached.
    pub(super) fn first_within<'text>(
        &mut self,
        text: &'text str,
        offset: usize,
        window: usize,
    ) -> Option<(&'text str, bool)> {
        let suffix = &text[offset..];
        if self.range.contains(&offset)
            && can_drop_sentence_prefix(&text[self.range.start..offset], suffix.chars().next()?)
        {
            // Only the newly discarded prefix needs checking on the next probe.
            self.range.start = offset;
            return Some((&text[self.range.clone()], false));
        }
        let (sentence, truncated) = FallbackLevel::Sentence.first_section_within(suffix, window)?;
        if !truncated {
            self.range = offset..offset + sentence.len();
        }
        Some((sentence, truncated))
    }
}

/// The first word of the last suffix probed, in absolute byte offsets.
#[derive(Debug, Default)]
pub(super) struct WordProbe {
    range: Range<usize>,
}

impl WordProbe {
    /// First word of `text[offset..]`. Segmenting a long run without word
    /// breaks takes time proportional to the run, so a later offset inside the
    /// same run reuses the previous result. On a miss, peek into the caller's
    /// iterator so it can continue with the same ICU segmentation pass.
    #[cfg(test)]
    pub(super) fn first<'text>(
        &mut self,
        text: &'text str,
        offset: usize,
        words: &mut Peekable<impl Iterator<Item = (usize, &'text str)>>,
    ) -> Option<&'text str> {
        self.first_within(text, offset, words, usize::MAX)
            .map(|(word, _)| word)
    }

    /// Like [`Self::first`], but a miss segments at most about `window` bytes
    /// before peeking. The ASCII reuse above does not cover a long run of
    /// other letters (accented Latin, Cyrillic), which ICU would otherwise
    /// segment to its end for every chunk. Returns `true` with a prefix of the
    /// first word when the word reaches the window; the caller's iterator is
    /// then left untouched and nothing is cached.
    pub(super) fn first_within<'text>(
        &mut self,
        text: &'text str,
        offset: usize,
        words: &mut Peekable<impl Iterator<Item = (usize, &'text str)>>,
        window: usize,
    ) -> Option<(&'text str, bool)> {
        let suffix = &text[offset..];
        // Dropping ASCII letters/digits before another one cannot change the word's end.
        // For other restarts, including on or across a non-ASCII scalar, ask ICU again.
        if self.range.contains(&offset)
            && suffix.starts_with(|c: char| c.is_ascii_alphanumeric())
            && text[self.range.start..offset]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric())
        {
            // Only the newly discarded prefix needs checking on the next probe.
            self.range.start = offset;
            return Some((&text[self.range.clone()], false));
        }
        // A word ends before a space, so a space inside the window means that the
        // iterator stops there too. This avoids segmenting the word twice.
        if window < suffix.len()
            && memchr::memchr(b' ', &suffix.as_bytes()[..window]).is_none_or(|at| at == 0)
        {
            if let Some((word, true)) = FallbackLevel::Word.first_section_within(suffix, window) {
                return Some((word, true));
            }
        }
        let &(_, word) = words.peek()?;
        self.range = offset..offset + word.len();
        Some((word, false))
    }
}

fn can_drop_sentence_prefix(prefix: &str, next: char) -> bool {
    let properties = CodePointMapData::<SentenceBreak>::new();
    let letter_or_number = |class| {
        matches!(
            class,
            SentenceBreak::Upper
                | SentenceBreak::Lower
                | SentenceBreak::OLetter
                | SentenceBreak::Numeric
        )
    };
    // In the UAX #29 sentence rules, no context before a letter or number can
    // affect a break *after* it. A leading space is different: it can carry a
    // pending terminator from the discarded prefix (e.g. "Hello.  World.").
    // Only reuse at a space if the prefix was ordinary text with no such context.
    match properties.get(next) {
        SentenceBreak::Sp => prefix.chars().all(|c| {
            let class = properties.get(c);
            letter_or_number(class)
                || matches!(
                    class,
                    SentenceBreak::Sp | SentenceBreak::Extend | SentenceBreak::Format
                )
        }),
        class => letter_or_number(class),
    }
}

/// When using a custom semantic level, it is possible that none of them will
/// be small enough to fit into the chunk size. In order to make sure we can
/// still move the cursor forward, we fallback to unicode segmentation.
#[derive(Clone, Copy, Debug, EnumIter, Eq, PartialEq, Ord, PartialOrd)]
pub enum FallbackLevel {
    /// Split by individual chars. May be larger than a single byte,
    /// but we don't go lower so we always have valid UTF str's.
    Char,
    /// Split by [unicode grapheme clusters](https://www.unicode.org/reports/tr29/#Grapheme_Cluster_Boundaries)    Grapheme,
    GraphemeCluster,
    /// Split by [unicode words](https://www.unicode.org/reports/tr29/#Word_Boundaries)
    Word,
    /// Split by [unicode sentences](https://www.unicode.org/reports/tr29/#Sentence_Boundaries)
    Sentence,
}

impl FallbackLevel {
    pub fn boundary_level_for_probe(self) -> Option<Self> {
        match self {
            Self::Sentence => Some(Self::Word),
            Self::Char | Self::GraphemeCluster | Self::Word => None,
        }
    }

    /// The first section of `text`, segmenting at most about `window` bytes.
    ///
    /// Returns `false` with the exact first section, or `true` with a prefix
    /// of it when the section may reach past the window. Cutting the text can
    /// only add boundaries (the rules that suppress a break look ahead), so the
    /// first boundary in the cut text is at or before the real one.
    pub fn first_section_within(self, text: &str, window: usize) -> Option<(&str, bool)> {
        if window >= text.len() {
            return self
                .sections(text)
                .next()
                .map(|(_, section)| (section, false));
        }

        let mut end = window.max(1);
        while !text.is_char_boundary(end) {
            end += 1;
        }

        match self.sections(&text[..end]).next() {
            // A boundary near the cut may disappear with more context.
            Some((_, section)) if section.len() >= end / 2 => Some((section, true)),
            // The boundary is final, so do not segment the section again.
            Some((_, section)) if self.boundary_is_final(&text[section.len()..end]) => {
                Some((section, false))
            }
            // A boundary well before the cut: confirm it on the whole text,
            // which only has to segment up to it.
            Some((_, section)) if section.len() < end => self
                .sections(text)
                .next()
                .map(|(_, section)| (section, false)),
            _ => Some((&text[..end], true)),
        }
    }

    /// Whether a boundary directly before `rest` stays when more text follows.
    /// `false` means that it must be confirmed.
    fn boundary_is_final(self, rest: &str) -> bool {
        match self {
            // The rules look at the next character only.
            Self::Char | Self::GraphemeCluster => !rest.is_empty(),
            Self::Word => false,
            // Only rule SB8 of UAX #29 looks further: it skips everything up to
            // the next letter, paragraph separator or terminator. A letter
            // directly after the boundary leaves it nothing to skip.
            Self::Sentence => rest.chars().next().is_some_and(|next| {
                matches!(
                    CodePointMapData::<SentenceBreak>::new().get(next),
                    SentenceBreak::Upper | SentenceBreak::Lower | SentenceBreak::OLetter
                )
            }),
        }
    }

    #[auto_enum(Iterator)]
    pub fn sections(self, text: &str) -> impl Iterator<Item = (usize, &str)> {
        match self {
            Self::Char => text.char_indices().map(move |(i, c)| {
                (
                    i,
                    text.get(i..i + c.len_utf8()).expect("char should be valid"),
                )
            }),
            Self::GraphemeCluster => GRAPHEME_SEGMENTER
                .segment_str(text)
                .tuple_windows()
                .map(|(i, j)| (i, &text[i..j])),
            Self::Word => WORD_SEGMENTER
                .segment_str(text)
                .tuple_windows()
                .map(|(i, j)| (i, &text[i..j])),
            Self::Sentence => SENTENCE_SEGMENTER
                .segment_str(text)
                .tuple_windows()
                .map(|(i, j)| (i, &text[i..j])),
        }
    }
}

#[cfg(test)]
mod tests {
    use strum::IntoEnumIterator;

    use super::*;

    #[test]
    fn only_the_first_ascii_word_probe_advances_icu() {
        let text = "abC123def456 next";
        let mut probe = WordProbe::default();
        let mut scanned = 0;
        for offset in 0..12 {
            let mut words = FallbackLevel::Word
                .sections(&text[offset..])
                .inspect(|_| scanned += 1)
                .peekable();
            assert_eq!(
                probe.first(text, offset, &mut words),
                Some(&text[offset..12])
            );
        }
        assert_eq!(scanned, 1);
    }

    #[test]
    fn word_probes_match_fresh_icu_at_each_restart() {
        for text in [
            "",
            "abc123def  hello.world 3.14 can't a_b",
            "aBébc7 猫123abc",
            "abc\u{301}def\u{200d}ghi ٢٣abc 日本語abc",
            "ab-cd\r\nxyz.  Q9",
        ] {
            let offsets = text
                .char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .collect::<Vec<_>>();
            for (i, &from) in offsets.iter().enumerate() {
                for &at in &offsets[i..] {
                    let mut probe = WordProbe::default();
                    let words_at =
                        |offset| FallbackLevel::Word.sections(&text[offset..]).peekable();
                    let _ = probe.first(text, from, &mut words_at(from));
                    let suffix = &text[at..];
                    let expected = WORD_SEGMENTER
                        .segment_str(suffix)
                        .nth(1)
                        .map(|end| &suffix[..end]);
                    assert_eq!(
                        probe.first(text, at, &mut words_at(at)),
                        expected,
                        "{text:?}: {from} -> {at}"
                    );
                }
            }
        }
    }

    #[test]
    fn restarting_can_remove_or_introduce_a_sentence_boundary() {
        let mut probe = SentenceProbe::default();
        let text = "Hello.  World.";
        assert_eq!(probe.first(text, 0), Some("Hello.  "));
        assert_eq!(probe.first(text, 6), Some("  World."));

        let mut probe = SentenceProbe::default();
        let text = "A.B. Next.";
        assert_eq!(probe.first(text, 0), Some("A.B. "));
        assert_eq!(probe.first(text, 1), Some("."));
    }

    #[test]
    fn sentence_probes_match_fresh_icu_at_each_restart() {
        for text in [
            "",
            "U.S.A.  Price: 3.14!  \"Really?\"  Next.",
            "A\u{301}.\u{200d}B. e\u{301}lan.  אָב。東京！",
            "٢.٣ ¿Qué tal?\r\n\u{2029}🦀!  Καλημέρα。",
        ] {
            let offsets = text
                .char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .collect::<Vec<_>>();
            for (i, &from) in offsets.iter().enumerate() {
                for &at in &offsets[i..] {
                    let mut probe = SentenceProbe::default();
                    let _ = probe.first(text, from);
                    let suffix = &text[at..];
                    let expected = SENTENCE_SEGMENTER
                        .segment_str(suffix)
                        .nth(1)
                        .map(|end| &suffix[..end]);
                    assert_eq!(probe.first(text, at), expected, "{text:?}: {from} → {at}");
                }
            }
        }
    }

    #[test]
    fn a_section_found_within_a_window_is_a_prefix_of_the_whole_section() {
        let texts = [
            "Short sentence one. Another sentence follows here. And a third.",
            "U.S. Senate. Rep. Smith said: \"Yes.\" then left. Next one here.",
            "東京都は日本の首都である。人口は約千四百万人だ！多くの企業がある？",
            "&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,&,",
        ];
        for text in texts {
            for level in FallbackLevel::iter() {
                let (_, expected) = level.sections(text).next().unwrap();
                for window in [
                    1,
                    5,
                    18,
                    19,
                    20,
                    40,
                    text.len() - 1,
                    text.len(),
                    text.len() + 10,
                ] {
                    let (section, truncated) = level.first_section_within(text, window).unwrap();
                    assert!(expected.starts_with(section), "{level:?} {window} {text:?}");
                    if !truncated {
                        assert_eq!(section, expected, "{level:?} {window} {text:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_final_section_matches_the_whole_text_for_every_short_combination() {
        // One character or more for each sentence break rule that looks ahead or back.
        let parts = [
            "a", "A", "1", ".", "!", " ", "\"", ",", "&", "\n", "\u{301}", "あ",
        ];
        for first in parts {
            for second in parts {
                for third in parts {
                    for last in parts {
                        // Padding puts the boundary well before the cut. `last`
                        // is outside the window and can remove the boundary.
                        for padding in ["&&&&&&&&", "bbbbbbbb", "BBBBBBBB"] {
                            let start = [first, second, third, padding].concat();
                            let text = [&start, last].concat();
                            for level in FallbackLevel::iter() {
                                let (section, truncated) =
                                    level.first_section_within(&text, start.len()).unwrap();
                                if !truncated {
                                    let (_, expected) = level.sections(&text).next().unwrap();
                                    assert_eq!(section, expected, "{level:?} {text:?}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_section_within_a_window_handles_long_runs_and_char_boundaries() {
        let text = "https://example.com/a 2026-01-01T00:00:00+02:00   ".repeat(2_000);
        let (section, truncated) = FallbackLevel::Sentence
            .first_section_within(&text, 1_000)
            .unwrap();
        assert!(truncated);
        assert!(section.len() <= 1_000);

        let unicode = "é".repeat(1_000);
        for window in 1..10 {
            for level in [FallbackLevel::Word, FallbackLevel::Sentence] {
                let (section, truncated) = level.first_section_within(&unicode, window).unwrap();
                assert!(truncated);
                assert!(unicode.is_char_boundary(section.len()));
                assert!(section.len() <= window + 1);
            }
        }
    }

    #[test]
    fn a_probe_miss_on_a_long_run_stops_at_the_window_and_caches_nothing() {
        // A run of punctuation has no sentence boundary and no reusable prefix.
        let ampersands = "&,".repeat(50_000);
        let mut sentences = SentenceProbe::default();
        let (section, truncated) = sentences.first_within(&ampersands, 0, 1_024).unwrap();
        assert!(truncated);
        assert!(section.len() <= 1_024);
        assert!(sentences.range.is_empty());

        // A run of non-ASCII letters is one word the ASCII reuse does not cover.
        let cyrillic = "жизнь".repeat(20_000);
        let mut words_probe = WordProbe::default();
        let mut words = FallbackLevel::Word.sections(&cyrillic).peekable();
        let (section, truncated) = words_probe
            .first_within(&cyrillic, 0, &mut words, 1_024)
            .unwrap();
        assert!(truncated);
        assert!(section.len() <= 1_024 + 1);
        assert!(words_probe.range.is_empty());
    }

    #[test]
    fn a_probe_within_a_window_matches_fresh_icu_when_the_section_ends_inside_it() {
        let text = "Hello world. Ünïcödé wörds here! 東京都は日本の首都である。Next.";
        let offsets = text.char_indices().map(|(i, _)| i).collect::<Vec<_>>();
        for &at in &offsets {
            let suffix = &text[at..];
            let mut sentences = SentenceProbe::default();
            if let Some((sentence, false)) = sentences.first_within(text, at, 64) {
                let expected = SENTENCE_SEGMENTER
                    .segment_str(suffix)
                    .nth(1)
                    .map(|end| &suffix[..end]);
                assert_eq!(Some(sentence), expected, "sentence at {at}");
            }

            let mut words_probe = WordProbe::default();
            let mut words = FallbackLevel::Word.sections(suffix).peekable();
            if let Some((word, false)) = words_probe.first_within(text, at, &mut words, 64) {
                let expected = WORD_SEGMENTER
                    .segment_str(suffix)
                    .nth(1)
                    .map(|end| &suffix[..end]);
                assert_eq!(Some(word), expected, "word at {at}");
            }
        }
    }
}
