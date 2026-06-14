use crate::component::Component;

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub struct Loader {
    pub message: String,
    frame: usize,
}

impl Loader {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            frame: 0,
        }
    }

    pub fn tick(&mut self) {
        self.frame = (self.frame + 1) % SPINNER_FRAMES.len();
    }
}

impl Component for Loader {
    fn render(&self, _width: u16) -> Vec<String> {
        vec![format!("{} {}", SPINNER_FRAMES[self.frame], self.message)]
    }

    fn invalidate(&mut self) {}
}
