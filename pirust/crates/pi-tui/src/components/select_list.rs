use crate::component::Component;
use crate::input::{HandleKey, KeyCode, KeyEvent};
use crate::utils::truncate_to_width;

pub struct SelectItem {
    pub value: String,
    pub label: String,
    pub description: Option<String>,
}

pub struct SelectList {
    items: Vec<SelectItem>,
    filtered: Vec<usize>,
    selected: usize,
    max_visible: usize,
    filter: String,
}

impl SelectList {
    pub fn new(items: Vec<SelectItem>, max_visible: usize) -> Self {
        let filtered: Vec<usize> = (0..items.len()).collect();
        Self {
            items,
            filtered,
            selected: 0,
            max_visible,
            filter: String::new(),
        }
    }

    pub fn set_filter(&mut self, filter: &str) {
        self.filter = filter.to_lowercase();
        self.filtered = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                item.label.to_lowercase().contains(&self.filter)
                    || item.value.to_lowercase().contains(&self.filter)
            })
            .map(|(i, _)| i)
            .collect();
        if self.selected >= self.filtered.len() {
            self.selected = 0;
        }
    }

    pub fn selected_item(&self) -> Option<&SelectItem> {
        self.filtered.get(self.selected).map(|&i| &self.items[i])
    }

    pub fn move_up(&mut self) {
        if self.selected > 0 {
            self.selected -= 1;
        }
    }

    pub fn move_down(&mut self) {
        if self.selected + 1 < self.filtered.len() {
            self.selected += 1;
        }
    }
}

impl Component for SelectList {
    fn render(&self, width: u16) -> Vec<String> {
        let count = self.filtered.len().min(self.max_visible);
        let start = if self.selected >= self.max_visible {
            self.selected - self.max_visible + 1
        } else {
            0
        };

        (start..start + count)
            .map(|i| {
                let item = &self.items[self.filtered[i]];
                let prefix = if i == self.selected { "> " } else { "  " };
                let line = if let Some(desc) = &item.description {
                    format!("{}{} - {}", prefix, item.label, desc)
                } else {
                    format!("{}{}", prefix, item.label)
                };
                // Truncate to the viewport width so a long label/description
                // never overflows the terminal line.
                truncate_to_width(&line, width as usize, "...")
            })
            .collect()
    }

    fn invalidate(&mut self) {}
}

impl HandleKey for SelectList {
    fn handle_key(&mut self, key: &KeyEvent) -> bool {
        match &key.code {
            KeyCode::Up => {
                self.move_up();
                true
            }
            KeyCode::Down => {
                self.move_down();
                true
            }
            KeyCode::Enter => true,
            KeyCode::Esc => true,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items() -> Vec<SelectItem> {
        vec![
            SelectItem {
                value: "a".into(),
                label: "apple".into(),
                description: None,
            },
            SelectItem {
                value: "b".into(),
                label: "banana".into(),
                description: None,
            },
            SelectItem {
                value: "c".into(),
                label: "world".into(),
                description: None,
            },
        ]
    }

    #[test]
    fn move_down_changes_selection() {
        let mut list = SelectList::new(items(), 10);
        assert_eq!(list.selected, 0);
        list.move_down();
        assert_eq!(list.selected, 1);
    }

    #[test]
    fn set_filter_works() {
        let mut list = SelectList::new(items(), 10);
        list.set_filter("wo");
        assert_eq!(list.filtered.len(), 1);
        assert_eq!(list.selected_item().unwrap().label, "world");
    }

    #[test]
    fn render_truncates_long_lines_to_width() {
        use crate::utils::visible_width;
        let list = SelectList::new(
            vec![SelectItem {
                value: "x".into(),
                label: "a".repeat(100),
                description: Some("b".repeat(100)),
            }],
            10,
        );
        let lines = list.render(20);
        assert_eq!(lines.len(), 1);
        assert!(
            visible_width(&lines[0]) <= 20,
            "line width {} exceeds 20",
            visible_width(&lines[0])
        );
        assert!(lines[0].ends_with("..."), "expected ellipsis on truncation");
    }
}
