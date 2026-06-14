use crate::component::Component;
use crate::utils::wrap_text;
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

pub struct Markdown {
    source: String,
}

impl Markdown {
    pub fn new(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
        }
    }

    pub fn set_source(&mut self, source: impl Into<String>) {
        self.source = source.into();
    }
}

impl Component for Markdown {
    fn render(&self, width: u16) -> Vec<String> {
        let mut lines: Vec<String> = Vec::new();
        let mut current = String::new();
        let mut in_code_block = false;
        let mut bold = false;
        let mut italic = false;
        let mut in_list = false;
        let mut list_prefix = String::new();

        let parser = Parser::new_ext(&self.source, Options::all());

        for event in parser {
            match event {
                Event::Start(Tag::Heading { level, .. }) => {
                    if !current.is_empty() {
                        lines.push(current.clone());
                        current.clear();
                    }
                    let prefix = match level {
                        HeadingLevel::H1 => "\x1b[1m# ",
                        HeadingLevel::H2 => "\x1b[1m## ",
                        HeadingLevel::H3 => "\x1b[1m### ",
                        _ => "\x1b[1m#### ",
                    };
                    current.push_str(prefix);
                }
                Event::End(TagEnd::Heading(_)) => {
                    current.push_str("\x1b[0m");
                    lines.push(current.clone());
                    current.clear();
                }
                Event::Start(Tag::Paragraph) => {
                    if !current.is_empty() {
                        lines.push(current.clone());
                        current.clear();
                    }
                }
                Event::End(TagEnd::Paragraph) => {
                    if !current.is_empty() {
                        let wrapped = wrap_text(&current, width);
                        for line in wrapped {
                            lines.push(line);
                        }
                        current.clear();
                    }
                    lines.push(String::new());
                }
                Event::Start(Tag::Strong) => {
                    bold = true;
                    current.push_str("\x1b[1m");
                }
                Event::End(TagEnd::Strong) => {
                    bold = false;
                    current.push_str("\x1b[0m");
                }
                Event::Start(Tag::Emphasis) => {
                    italic = true;
                    current.push_str("\x1b[3m");
                }
                Event::End(TagEnd::Emphasis) => {
                    italic = false;
                    current.push_str("\x1b[0m");
                }
                Event::Start(Tag::CodeBlock(_)) => {
                    in_code_block = true;
                    if !current.is_empty() {
                        lines.push(current.clone());
                        current.clear();
                    }
                }
                Event::End(TagEnd::CodeBlock) => {
                    in_code_block = false;
                }
                Event::Start(Tag::List(_)) => {
                    in_list = true;
                    list_prefix = "• ".to_string();
                }
                Event::End(TagEnd::List(_)) => {
                    in_list = false;
                    list_prefix.clear();
                }
                Event::Start(Tag::Item) => {
                    if !current.is_empty() {
                        lines.push(current.clone());
                        current.clear();
                    }
                    current.push_str(&list_prefix);
                }
                Event::End(TagEnd::Item) => {
                    if !current.is_empty() {
                        lines.push(current.clone());
                        current.clear();
                    }
                }
                Event::Text(text) => {
                    if in_code_block {
                        for line in text.lines() {
                            lines.push(format!("    {}", line));
                        }
                    } else {
                        current.push_str(&text);
                    }
                }
                Event::Code(code) => {
                    current.push('`');
                    current.push_str(&code);
                    current.push('`');
                }
                Event::SoftBreak | Event::HardBreak => {
                    current.push(' ');
                }
                _ => {
                    // suppress unused var warnings
                    let _ = (bold, italic, in_list);
                }
            }
        }

        if !current.is_empty() {
            lines.push(current);
        }

        lines
    }

    fn invalidate(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_heading_bold() {
        let md = Markdown::new("# Hello\n**bold**");
        let lines = md.render(80);
        let all = lines.join("\n");
        // Should contain ANSI bold code
        assert!(all.contains("\x1b[1m"), "Expected bold ANSI in: {:?}", all);
    }
}
