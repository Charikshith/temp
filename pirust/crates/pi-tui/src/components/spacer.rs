use crate::component::Component;

pub struct Spacer {
    pub lines: u16,
}

impl Spacer {
    pub fn new(lines: u16) -> Self {
        Self { lines }
    }
}

impl Component for Spacer {
    fn render(&self, _width: u16) -> Vec<String> {
        (0..self.lines).map(|_| String::new()).collect()
    }

    fn invalidate(&mut self) {}
}
