#[derive(Debug, Clone, PartialEq)]
pub enum KeyCode {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    Tab,
    BackTab,
    Esc,
    F(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KeyModifiers {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KeyEvent {
    pub code: KeyCode,
    pub modifiers: KeyModifiers,
}

impl KeyEvent {
    pub fn new(code: KeyCode) -> Self {
        Self {
            code,
            modifiers: KeyModifiers::default(),
        }
    }

    pub fn ctrl(code: KeyCode) -> Self {
        Self {
            code,
            modifiers: KeyModifiers {
                ctrl: true,
                ..Default::default()
            },
        }
    }
}

pub fn crossterm_to_key(ev: crossterm::event::KeyEvent) -> Option<KeyEvent> {
    use crossterm::event::{KeyCode as CK, KeyModifiers as CM};

    let modifiers = KeyModifiers {
        ctrl: ev.modifiers.contains(CM::CONTROL),
        alt: ev.modifiers.contains(CM::ALT),
        shift: ev.modifiers.contains(CM::SHIFT),
    };

    let code = match ev.code {
        CK::Char(c) => KeyCode::Char(c),
        CK::Enter => KeyCode::Enter,
        CK::Backspace => KeyCode::Backspace,
        CK::Delete => KeyCode::Delete,
        CK::Left => KeyCode::Left,
        CK::Right => KeyCode::Right,
        CK::Up => KeyCode::Up,
        CK::Down => KeyCode::Down,
        CK::Home => KeyCode::Home,
        CK::End => KeyCode::End,
        CK::PageUp => KeyCode::PageUp,
        CK::PageDown => KeyCode::PageDown,
        CK::Tab => KeyCode::Tab,
        CK::BackTab => KeyCode::BackTab,
        CK::Esc => KeyCode::Esc,
        CK::F(n) => KeyCode::F(n),
        _ => return None,
    };

    Some(KeyEvent { code, modifiers })
}

pub trait HandleKey {
    fn handle_key(&mut self, key: &KeyEvent) -> bool;
}
