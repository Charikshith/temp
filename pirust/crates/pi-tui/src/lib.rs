pub mod component;
pub mod components;
pub mod input;
pub mod renderer;
pub mod terminal;
pub mod utils;

pub use component::{Component, Container};
pub use input::{HandleKey, KeyCode, KeyEvent, KeyModifiers};
pub use renderer::Tui;
#[cfg(not(test))]
pub use terminal::CrosstermTerminal;
pub use terminal::{Terminal, TestTerminal};
