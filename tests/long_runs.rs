//! Long runs without a sentence, word or grapheme cluster boundary, at a fixed
//! capacity.
//!
//! The first fallback sections are sought within a window that grows until it
//! holds more than one chunk, so such a run is not segmented to its end for
//! every chunk. These tests pin that the chunks stay full: the window never
//! ends a chunk before the capacity does.
#[cfg(feature = "markdown")]
use text_splitter::MarkdownSplitter;
use text_splitter::{Characters, ChunkConfig, ChunkSizer, TextSplitter};

fn runs() -> Vec<String> {
    vec![
        // Punctuation: no sentence boundary and every character a word.
        "&,".repeat(20_000),
        // Non-ASCII letters: one word, which the ASCII word reuse does not cover.
        "é".repeat(20_000),
        "жизнь".repeat(5_000),
        // One grapheme cluster: a letter with combining marks, and a run of
        // Hangul leading consonants (jamo).
        format!("a{}", "\u{301}".repeat(20_000)),
        "\u{1100}".repeat(20_000),
        // A run that ends: the window must not cut the chunk before the break.
        format!("{} Then a sentence. And another one.", "ж".repeat(9_000)),
    ]
}

/// The chunks cover the text in order, each fits, and each chunk but the last
/// cannot take the next character, so the window did not shorten it.
fn assert_full_and_maximal<S: ChunkSizer>(
    text: &str,
    chunks: &[(usize, &str)],
    sizer: &S,
    capacity: usize,
) {
    let mut end = 0;
    for (index, &(offset, chunk)) in chunks.iter().enumerate() {
        assert_eq!(offset, end, "chunk {index} starts where the previous ended");
        assert!(sizer.size(chunk) <= capacity, "chunk {index} fits");
        end = offset + chunk.len();
        if let Some(next) = text[end..].chars().next() {
            let longer = &text[offset..end + next.len_utf8()];
            let uniform = !chunk.contains(' ') && !longer.ends_with(' ');
            if uniform {
                assert!(
                    sizer.size(longer) > capacity,
                    "chunk {index} could take one more character"
                );
            }
        }
    }
    assert_eq!(end, text.len(), "the chunks cover the text");
}

#[test]
fn long_runs_split_into_full_chunks_with_text_splitter() {
    for text in runs() {
        for capacity in [7, 65, 300] {
            let splitter = TextSplitter::new(
                ChunkConfig::new(capacity)
                    .with_sizer(Characters)
                    .with_trim(false),
            );
            let chunks = splitter.chunk_indices(&text).collect::<Vec<_>>();
            assert_full_and_maximal(&text, &chunks, &Characters, capacity);
        }
    }
}

#[cfg(feature = "markdown")]
#[test]
fn long_runs_split_into_full_chunks_with_markdown_splitter() {
    for text in runs() {
        for capacity in [7, 65, 300] {
            let splitter = MarkdownSplitter::new(
                ChunkConfig::new(capacity)
                    .with_sizer(Characters)
                    .with_trim(false),
            );
            let chunks = splitter.chunk_indices(&text).collect::<Vec<_>>();
            assert_full_and_maximal(&text, &chunks, &Characters, capacity);
        }
    }
}

/// A word prefix that fits inside the window must not let the whole word
/// through. Cutting the window just after a period creates a word boundary that
/// disappears once the following letter is included.
#[cfg(feature = "tiktoken-rs")]
#[test]
fn a_fitting_prefix_never_lets_a_longer_section_exceed_the_capacity() {
    let tokenizer = tiktoken_rs::cl100k_base().unwrap();
    let text = format!("{}a{}", "_".repeat(1022), ".y".repeat(2_000));
    let splitter = TextSplitter::new(ChunkConfig::new(20).with_sizer(&tokenizer).with_trim(false));

    let chunks = splitter.chunk_indices(&text).collect::<Vec<_>>();

    assert_eq!(chunks[0], (0, &text[..1023]));
    for (offset, chunk) in chunks {
        assert!(tokenizer.size(chunk) <= 20, "chunk at {offset} fits");
    }
}

/// The same with a monotone sizer: a prefix fitting does not mean its whole
/// section fits.
#[test]
fn a_fitting_prefix_never_lets_a_longer_section_exceed_a_monotone_capacity() {
    struct PerKilobyte;

    impl ChunkSizer for PerKilobyte {
        fn size(&self, chunk: &str) -> usize {
            chunk.len().div_ceil(1023)
        }
    }

    let text = "A.B.C.D.".repeat(2_000);
    let splitter = TextSplitter::new(ChunkConfig::new(1).with_sizer(PerKilobyte).with_trim(false));

    let chunks = splitter.chunk_indices(&text).collect::<Vec<_>>();

    assert_eq!(chunks[0], (0, &text[..1023]));
    for (offset, chunk) in chunks {
        assert!(PerKilobyte.size(chunk) <= 1, "chunk at {offset} fits");
    }
}

/// A sizer can charge less than one unit per byte (a dense tokenizer can fit
/// 128 bytes in a token). The first window then holds less than a chunk, and
/// it must grow rather than end the chunk early.
#[test]
fn the_window_grows_when_a_chunk_spans_more_bytes_than_it() {
    struct PerHundredBytes;

    impl ChunkSizer for PerHundredBytes {
        fn size(&self, chunk: &str) -> usize {
            chunk.len().div_ceil(100)
        }
    }

    let text = "&,".repeat(20_000);
    let splitter = TextSplitter::new(
        ChunkConfig::new(50)
            .with_sizer(PerHundredBytes)
            .with_trim(false),
    );
    let chunks = splitter.chunk_indices(&text).collect::<Vec<_>>();

    assert_eq!(chunks.len(), 8);
    assert!(chunks.iter().all(|(_, chunk)| chunk.len() == 5_000));
}

/// A ranged capacity sizes the whole first section, because a sizer can count
/// the section as smaller than its prefixes.
#[test]
fn a_ranged_capacity_keeps_a_section_that_fits_only_as_a_whole() {
    struct SmallAsAWhole(usize);

    impl ChunkSizer for SmallAsAWhole {
        fn size(&self, chunk: &str) -> usize {
            if chunk.len() == self.0 {
                1
            } else {
                chunk.len()
            }
        }
    }

    let text = "é".repeat(2_000);
    let splitter = TextSplitter::new(
        ChunkConfig::new(1..=10)
            .with_sizer(SmallAsAWhole(text.len()))
            .with_trim(false),
    );

    assert_eq!(splitter.chunks(&text).collect::<Vec<_>>(), [text.as_str()]);
}
