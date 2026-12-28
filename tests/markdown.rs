//! Test for `MarkdownSplitter` behavior.
use std::fs;

use fake::{Fake, Faker};
use itertools::Itertools;
use more_asserts::assert_le;
#[cfg(feature = "markdown")]
use text_splitter::{ChunkConfig, MarkdownSplitter};

#[cfg(feature = "markdown")]
#[test]
fn random_chunk_size() {
    let text = fs::read_to_string("tests/inputs/markdown/github_flavored.md").unwrap();

    for _ in 0..10 {
        let max_characters = Faker.fake();
        let splitter = MarkdownSplitter::new(ChunkConfig::new(max_characters).with_trim(false));
        let chunks = splitter.chunks(&text).collect::<Vec<_>>();

        assert_eq!(chunks.join(""), text);
        for chunk in chunks {
            assert_le!(chunk.chars().count(), max_characters);
        }
    }
}

#[cfg(feature = "markdown")]
#[test]
fn random_chunk_indices_increase() {
    let text = fs::read_to_string("tests/inputs/markdown/github_flavored.md").unwrap();

    for _ in 0..10 {
        let max_characters = Faker.fake::<usize>();
        let splitter = MarkdownSplitter::new(ChunkConfig::new(max_characters).with_trim(false));
        let indices = splitter.chunk_indices(&text).map(|(i, _)| i);

        assert!(indices.tuple_windows().all(|(a, b)| a < b));
    }
}

#[cfg(feature = "markdown")]
#[test]
fn fallsback_to_normal_text_split_if_no_markdown_content() {
    let chunk_config = ChunkConfig::new(10).with_trim(false);
    let splitter = MarkdownSplitter::new(chunk_config);
    let text = "Some text\n\nfrom a\ndocument";
    let chunks = splitter.chunks(text).collect::<Vec<_>>();

    assert_eq!(["Some text\n", "\nfrom a\n", "document"].to_vec(), chunks);
}

#[cfg(feature = "markdown")]
#[test]
fn split_by_rule() {
    let splitter = MarkdownSplitter::new(ChunkConfig::new(12).with_trim(false));
    let text = "Some text\n\n---\n\nwith a rule";
    let chunks = splitter.chunks(text).collect::<Vec<_>>();

    assert_eq!(["Some text\n\n", "---\n", "\nwith a rule"].to_vec(), chunks);
}

#[cfg(feature = "markdown")]
#[test]
fn split_by_rule_trim() {
    let splitter = MarkdownSplitter::new(12);
    let text = "Some text\n\n---\n\nwith a rule";
    let chunks = splitter.chunks(text).collect::<Vec<_>>();

    assert_eq!(["Some text", "---", "with a rule"].to_vec(), chunks);
}

#[cfg(feature = "markdown")]
#[test]
fn split_by_headers() {
    let splitter = MarkdownSplitter::new(ChunkConfig::new(30).with_trim(false));
    let text = "# Header 1\n\nSome text\n\n## Header 2\n\nwith headings\n";
    let chunks = splitter.chunks(text).collect::<Vec<_>>();

    assert_eq!(
        [
            "# Header 1\n\nSome text\n\n",
            "## Header 2\n\nwith headings\n"
        ]
        .to_vec(),
        chunks
    );
}

#[cfg(feature = "markdown")]
#[test]
fn subheadings_grouped_with_top_header() {
    let splitter = MarkdownSplitter::new(ChunkConfig::new(60).with_trim(false));
    let text = "# Header 1\n\nSome text\n\n## Header 2\n\nwith headings\n\n### Subheading\n\nand more text\n";
    let chunks = splitter.chunks(text).collect::<Vec<_>>();

    assert_eq!(
        [
            "# Header 1\n\nSome text\n\n",
            "## Header 2\n\nwith headings\n\n### Subheading\n\nand more text\n"
        ]
        .to_vec(),
        chunks
    );
}

#[cfg(feature = "markdown")]
#[test]
fn trimming_doesnt_trim_block_level_indentation_if_multiple_items() {
    let splitter = MarkdownSplitter::new(48);
    let text = "* Really long list item that is too big to fit\n\n  * Some Indented Text\n\n  * More Indented Text\n\n";
    let chunks = splitter.chunks(text).collect::<Vec<_>>();

    assert_eq!(
        [
            "* Really long list item that is too big to fit",
            "  * Some Indented Text\n\n  * More Indented Text"
        ]
        .to_vec(),
        chunks
    );
}

#[cfg(feature = "markdown")]
#[test]
fn trimming_does_trim_block_level_indentation_if_only_one_item() {
    let splitter = MarkdownSplitter::new(30);
    let text = "1. Really long list item\n\n  1. Some Indented Text\n\n  2. More Indented Text\n\n";
    let chunks = splitter.chunks(text).collect::<Vec<_>>();

    assert_eq!(
        [
            "1. Really long list item",
            "1. Some Indented Text",
            "2. More Indented Text"
        ]
        .to_vec(),
        chunks
    );
}

#[cfg(feature = "markdown")]
#[test]
fn long_ascii_word_after_a_heading() {
    let text = format!("# H\n\n{}", "aB09".repeat(1_024));
    let splitter = MarkdownSplitter::new(1_000);
    assert_eq!(
        splitter.chunk_indices(&text).collect::<Vec<_>>(),
        [
            (0, "# H"),
            (5, &text[5..1005]),
            (1005, &text[1005..2005]),
            (2005, &text[2005..3005]),
            (3005, &text[3005..4005]),
            (4005, &text[4005..]),
        ]
    );
}

#[cfg(feature = "markdown")]
#[test]
fn skip_base64_images_preserves_source_offsets() {
    let text = format!(
        "Café\n\n![図](data:image/png;base64,{})\n\n終",
        "QUJD".repeat(51_200)
    );
    let splitter = MarkdownSplitter::new(512).with_skip_base64_images(true);
    let chunks = splitter.chunk_indices(&text).collect::<Vec<_>>();
    assert_eq!(chunks.len(), 2);
    let end = text.find('終').unwrap();
    assert_eq!(chunks, [(0, "Café"), (end, "終")]);
    let last = splitter.chunk_char_indices(&text).last().unwrap();
    assert_eq!(last.byte_offset, end);
    assert_eq!(last.char_offset, text[..end].chars().count());
    assert_eq!(last.chunk, "終");
}

#[cfg(feature = "markdown")]
#[test]
fn skip_base64_images_only_skips_inline_image_syntax() {
    let keep = concat!(
        "![file](image.png) [link](data:image/png;base64,QUJD)\n",
        "![text](data:text/plain;base64,QUJD) ![svg](data:image/svg+xml,%3Csvg%3E)\n",
        "![missing subtype](data:image/;base64,QUJD) ![param](data:image/png;base64=yes,QUJD)\n",
        "`![code](data:image/png;base64,QUJD)`\n\n",
        "```md\n![code](data:image/png;base64,QUJD)\n```\n\n",
        "![reference][id]\n\n[id]: data:image/png;base64,QUJD\n\n",
    );
    let image = "![alt](<DATA:IMAGE/svg+xml;charset=utf-8;BASE64,QUJD> \"title\")";
    let text = format!("{image}{keep}{image}{image}end");
    let splitter = MarkdownSplitter::new(ChunkConfig::new(512).with_trim(false));
    assert_eq!(splitter.chunks(&text).collect::<String>(), text);
    let splitter = splitter.with_skip_base64_images(true);
    assert_eq!(splitter.chunks(&text).collect::<Vec<_>>(), [keep, "end"]);
    assert_eq!(splitter.chunks(image).next(), None);
    let nested = format!("![outer {image}](data:image/png;base64,QUJD)end");
    assert_eq!(splitter.chunks(&nested).collect::<Vec<_>>(), ["end"]);
}

#[cfg(feature = "markdown")]
#[test]
fn skip_base64_images_breaks_overlap_at_the_image() {
    let text = "abcdef![x](data:image/png;base64,QUJD)ghijkl";
    let splitter = MarkdownSplitter::new(ChunkConfig::new(4).with_overlap(2).unwrap())
        .with_skip_base64_images(true);
    let after = text.find("ghijkl").unwrap();
    assert_eq!(
        splitter.chunk_indices(text).collect::<Vec<_>>(),
        [
            (0, "abcd"),
            (2, "cdef"),
            (after, "ghij"),
            (after + 2, "ijkl")
        ]
    );
}

#[cfg(feature = "markdown")]
#[test]
fn skip_base64_images_keeps_payload_out_of_the_sizer_and_stops_on_error() {
    struct CheckedSizer;
    impl text_splitter::TryChunkSizer for CheckedSizer {
        type Error = ();

        fn try_size(&self, chunk: &str) -> Result<usize, Self::Error> {
            assert!(!chunk.contains("QUJD"));
            assert!(!chunk.contains("later"));
            if chunk.contains('!') {
                Err(())
            } else {
                Ok(chunk.chars().count())
            }
        }
    }

    let image = "![](data:image/png;base64,QUJD)";
    let text = format!("ok{image}!{image}later");
    let splitter = MarkdownSplitter::new(ChunkConfig::new(64).with_sizer(CheckedSizer))
        .with_skip_base64_images(true);
    let mut chunks = splitter.try_chunks(&text);
    assert_eq!(chunks.next(), Some(Ok("ok")));
    assert_eq!(chunks.next(), Some(Err(())));
    assert_eq!(chunks.next(), None);
}
