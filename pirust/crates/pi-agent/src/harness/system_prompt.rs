//! System-prompt helpers.
//!
//! Ports `packages/agent/src/harness/system-prompt.ts`.
//! Provides `format_skills_for_system_prompt` (the `<available_skills>` block).

use crate::harness::agent_harness::Skill;

// ---------------------------------------------------------------------------
// XML escaping
// ---------------------------------------------------------------------------

fn escape_xml(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Build the `<available_skills>` block for injection into the system prompt.
/// Ports `formatSkillsForSystemPrompt`.
///
/// Returns an empty string when there are no visible (non-`disable_model_invocation`) skills.
pub fn format_skills_for_system_prompt(skills: &[Skill]) -> String {
    let visible: Vec<&Skill> = skills
        .iter()
        .filter(|s| !s.disable_model_invocation)
        .collect();
    if visible.is_empty() {
        return String::new();
    }

    let mut lines = vec![
        "The following skills provide specialized instructions for specific tasks.".to_string(),
        "Read the full skill file when the task matches its description.".to_string(),
        "When a skill file references a relative path, resolve it against the skill directory (parent of SKILL.md / dirname of the path) and use that absolute path in tool commands.".to_string(),
        String::new(),
        "<available_skills>".to_string(),
    ];

    for skill in &visible {
        lines.push("  <skill>".to_string());
        lines.push(format!("    <name>{}</name>", escape_xml(&skill.name)));
        lines.push(format!(
            "    <description>{}</description>",
            escape_xml(&skill.description)
        ));
        lines.push(format!(
            "    <location>{}</location>",
            escape_xml(&skill.file_path)
        ));
        lines.push("  </skill>".to_string());
    }

    lines.push("</available_skills>".to_string());
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_skill(name: &str, description: &str, disable: bool) -> Skill {
        Skill {
            name: name.to_string(),
            description: description.to_string(),
            content: "content".to_string(),
            file_path: format!("/skills/{}/SKILL.md", name),
            disable_model_invocation: disable,
        }
    }

    #[test]
    fn empty_when_no_skills() {
        assert_eq!(format_skills_for_system_prompt(&[]), "");
    }

    #[test]
    fn empty_when_all_disabled() {
        let skills = vec![make_skill("foo", "Foo skill", true)];
        assert_eq!(format_skills_for_system_prompt(&skills), "");
    }

    #[test]
    fn formats_visible_skills() {
        let skills = vec![
            make_skill("foo", "Does foo things", false),
            make_skill("bar", "Does bar things", false),
        ];
        let out = format_skills_for_system_prompt(&skills);
        assert!(out.contains("<available_skills>"));
        assert!(out.contains("</available_skills>"));
        assert!(out.contains("<name>foo</name>"));
        assert!(out.contains("<description>Does foo things</description>"));
        assert!(out.contains("<location>/skills/foo/SKILL.md</location>"));
        assert!(out.contains("<name>bar</name>"));
    }

    #[test]
    fn disabled_skill_excluded() {
        let skills = vec![
            make_skill("visible", "Visible", false),
            make_skill("hidden", "Hidden", true),
        ];
        let out = format_skills_for_system_prompt(&skills);
        assert!(out.contains("<name>visible</name>"));
        assert!(!out.contains("<name>hidden</name>"));
    }

    #[test]
    fn xml_escaping() {
        let skill = Skill {
            name: "a".to_string(),
            description: "A <b> & \"c\" skill".to_string(),
            content: "".to_string(),
            file_path: "/skills/a/SKILL.md".to_string(),
            disable_model_invocation: false,
        };
        let out = format_skills_for_system_prompt(&[skill]);
        assert!(out.contains("A &lt;b&gt; &amp; &quot;c&quot; skill"));
    }
}
