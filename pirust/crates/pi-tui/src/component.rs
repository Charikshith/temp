pub trait Component {
    fn render(&self, width: u16) -> Vec<String>;
    fn invalidate(&mut self);
}

pub struct Container {
    pub children: Vec<Box<dyn Component>>,
}

impl Container {
    pub fn new() -> Self {
        Self {
            children: Vec::new(),
        }
    }

    pub fn add(&mut self, c: impl Component + 'static) {
        self.children.push(Box::new(c));
    }

    pub fn clear(&mut self) {
        self.children.clear();
    }
}

impl Default for Container {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for Container {
    fn render(&self, width: u16) -> Vec<String> {
        self.children.iter().flat_map(|c| c.render(width)).collect()
    }

    fn invalidate(&mut self) {
        for c in &mut self.children {
            c.invalidate();
        }
    }
}
