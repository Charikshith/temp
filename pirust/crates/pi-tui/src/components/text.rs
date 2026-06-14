use crate::component::Component;
use crate::utils::wrap_text;

pub struct Text {
    text: String,
    padding_x: u16,
    padding_y: u16,
}

impl Text {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            padding_x: 0,
            padding_y: 0,
        }
    }

    pub fn with_padding(text: impl Into<String>, px: u16, py: u16) -> Self {
        Self {
            text: text.into(),
            padding_x: px,
            padding_y: py,
        }
    }

    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }
}

impl Component for Text {
    fn render(&self, width: u16) -> Vec<String> {
        let inner_width = width.saturating_sub(self.padding_x * 2);
        let wrapped = wrap_text(&self.text, inner_width);
        let pad_left = " ".repeat(self.padding_x as usize);
        let mut lines = Vec::new();

        // Top padding
        for _ in 0..self.padding_y {
            lines.push(String::new());
        }

        for line in wrapped {
            lines.push(format!("{}{}", pad_left, line));
        }

        // Bottom padding
        for _ in 0..self.padding_y {
            lines.push(String::new());
        }

        lines
    }

    fn invalidate(&mut self) {}
}
