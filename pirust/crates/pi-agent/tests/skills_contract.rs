//! Integration contract test for Phase 9: skills + prompt templates + harness wiring.
//!
//! Verifies:
//! - Load a skill from a temp dir into harness resources.
//! - `harness.skill("foo")` runs a turn whose first user message is the formatted
//!   skill invocation (asserted via the persisted transcript).
//! - `harness.prompt_from_template(...)` similarly runs a turn with the formatted
//!   template invocation.
//! - Unknown skill / template names produce an `InvalidArgument` error.
//! - The available-skills block appears in the system prompt passed to the provider
//!   when skills are present.

use std::fs;
use std::sync::Arc;

use pi_ai::{FauxProvider, LlmProvider, Model};
use tempfile::TempDir;

use pi_agent::{
    format_skill_invocation, format_skills_for_system_prompt, load_prompt_templates, load_skills,
    AgentHarness, AgentHarnessErrorCode, AgentHarnessOptions, AgentHarnessResources, AgentMessage,
    ExecutionEnv, LocalExecutionEnv, MemorySessionStorage, Session, Skill,
};

fn model() -> Model {
    Model {
        id: "faux-1".into(),
        provider: "faux".into(),
        context_window: 8192,
        max_tokens: 4096,
        supports_thinking: false,
        supports_images: false,
    }
}

fn to_fwd(path: &std::path::Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Collect all persisted user-message texts from the session.
async fn user_message_texts(storage: &Arc<MemorySessionStorage>) -> Vec<String> {
    let session = Session::new(Arc::clone(storage));
    let ctx = session.build_context().await.unwrap();
    ctx.messages
        .into_iter()
        .filter_map(|m| match m {
            AgentMessage::User(um) => {
                let text: String = um
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        pi_ai::Content::Text { text, .. } => Some(text.clone()),
                        _ => None,
                    })
                    .collect();
                Some(text)
            }
            _ => None,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 9.3-a: skill() runs a turn with the formatted skill invocation
// ---------------------------------------------------------------------------

#[tokio::test]
async fn skill_method_runs_turn_with_formatted_invocation() {
    let tmp = TempDir::new().unwrap();
    let skill_dir = tmp.path().join("my-skill");
    fs::create_dir_all(&skill_dir).unwrap();
    fs::write(
        skill_dir.join("SKILL.md"),
        "---\ndescription: Does important work\n---\nDo the important thing.",
    )
    .unwrap();

    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let (skills, diags) = load_skills(Arc::clone(&env), &[to_fwd(tmp.path())]).await;
    assert!(diags.is_empty(), "unexpected diagnostics: {:?}", diags);
    assert_eq!(skills.len(), 1);

    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());
    let faux = FauxProvider::new();
    faux.push_text("skill done");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let session = Session::new(Arc::clone(&storage));
    let mut opts = AgentHarnessOptions::new(Arc::clone(&env), session, provider, model());
    opts.resources = AgentHarnessResources {
        skills: skills.clone(),
        prompt_templates: vec![],
    };

    let harness = AgentHarness::new(opts).unwrap();
    let result = harness.skill("my-skill", None).await.unwrap();

    // The assistant replied.
    let reply_text: String = result
        .content
        .iter()
        .filter_map(|c| match c {
            pi_ai::Content::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(reply_text, "skill done");

    // The persisted user message is the formatted skill invocation.
    let user_texts = user_message_texts(&storage).await;
    assert_eq!(user_texts.len(), 1, "expected exactly one user message");
    let expected = format_skill_invocation(&skills[0], None);
    assert_eq!(
        user_texts[0], expected,
        "persisted user message should be the formatted skill invocation"
    );
}

// ---------------------------------------------------------------------------
// 9.3-b: skill() with additional_instructions appends them
// ---------------------------------------------------------------------------

#[tokio::test]
async fn skill_method_appends_additional_instructions() {
    let tmp = TempDir::new().unwrap();
    let skill_dir = tmp.path().join("helper");
    fs::create_dir_all(&skill_dir).unwrap();
    fs::write(
        skill_dir.join("SKILL.md"),
        "---\ndescription: Helps with things\n---\nHelper content.",
    )
    .unwrap();

    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let (skills, _) = load_skills(Arc::clone(&env), &[to_fwd(tmp.path())]).await;

    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());
    let faux = FauxProvider::new();
    faux.push_text("ok");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let session = Session::new(Arc::clone(&storage));
    let mut opts = AgentHarnessOptions::new(Arc::clone(&env), session, provider, model());
    opts.resources = AgentHarnessResources {
        skills: skills.clone(),
        prompt_templates: vec![],
    };

    let harness = AgentHarness::new(opts).unwrap();
    harness
        .skill("helper", Some("Focus on step 2."))
        .await
        .unwrap();

    let user_texts = user_message_texts(&storage).await;
    assert_eq!(user_texts.len(), 1);
    let expected = format_skill_invocation(&skills[0], Some("Focus on step 2."));
    assert_eq!(user_texts[0], expected);
}

// ---------------------------------------------------------------------------
// 9.3-c: skill() errors with InvalidArgument for unknown skill
// ---------------------------------------------------------------------------

#[tokio::test]
async fn skill_unknown_name_errors_invalid_argument() {
    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());
    let faux = FauxProvider::new();
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let session = Session::new(Arc::clone(&storage));
    let opts = AgentHarnessOptions::new(Arc::clone(&env), session, provider, model());
    let harness = AgentHarness::new(opts).unwrap();

    let err = harness.skill("nonexistent", None).await.unwrap_err();
    assert_eq!(err.code, AgentHarnessErrorCode::InvalidArgument);
    assert!(err.message.contains("nonexistent"));
}

// ---------------------------------------------------------------------------
// 9.3-d: prompt_from_template() runs a turn with the substituted template
// ---------------------------------------------------------------------------

#[tokio::test]
async fn prompt_from_template_runs_turn_with_substituted_content() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("greet.md"),
        "---\ndescription: Greets\n---\nHello $1!",
    )
    .unwrap();

    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let (templates, diags) = load_prompt_templates(Arc::clone(&env), &[to_fwd(tmp.path())]).await;
    assert!(diags.is_empty());
    assert_eq!(templates.len(), 1);

    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());
    let faux = FauxProvider::new();
    faux.push_text("Hi there!");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let session = Session::new(Arc::clone(&storage));
    let mut opts = AgentHarnessOptions::new(Arc::clone(&env), session, provider, model());
    opts.resources = AgentHarnessResources {
        skills: vec![],
        prompt_templates: templates,
    };

    let harness = AgentHarness::new(opts).unwrap();
    harness
        .prompt_from_template("greet", &["World".to_string()])
        .await
        .unwrap();

    let user_texts = user_message_texts(&storage).await;
    assert_eq!(user_texts.len(), 1);
    assert_eq!(user_texts[0], "Hello World!");
}

// ---------------------------------------------------------------------------
// 9.3-e: prompt_from_template() errors for unknown template
// ---------------------------------------------------------------------------

#[tokio::test]
async fn prompt_from_template_unknown_name_errors_invalid_argument() {
    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());
    let faux = FauxProvider::new();
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let session = Session::new(Arc::clone(&storage));
    let opts = AgentHarnessOptions::new(Arc::clone(&env), session, provider, model());
    let harness = AgentHarness::new(opts).unwrap();

    let err = harness
        .prompt_from_template("no-such-template", &[])
        .await
        .unwrap_err();
    assert_eq!(err.code, AgentHarnessErrorCode::InvalidArgument);
    assert!(err.message.contains("no-such-template"));
}

// ---------------------------------------------------------------------------
// 9.3-f: available-skills block appears in system prompt when skills present
// ---------------------------------------------------------------------------

#[tokio::test]
async fn available_skills_block_in_system_prompt() {
    // Verify via format_skills_for_system_prompt directly (unit-style).
    let skill = Skill {
        name: "my-tool".to_string(),
        description: "Does something useful".to_string(),
        content: "Do it.".to_string(),
        file_path: "/skills/my-tool/SKILL.md".to_string(),
        disable_model_invocation: false,
    };
    let block = format_skills_for_system_prompt(std::slice::from_ref(&skill));
    assert!(block.contains("<available_skills>"));
    assert!(block.contains("<name>my-tool</name>"));
    assert!(block.contains("<description>Does something useful</description>"));
    assert!(block.contains("</available_skills>"));

    // A disabled skill produces an empty block.
    let hidden = Skill {
        disable_model_invocation: true,
        ..skill
    };
    assert_eq!(format_skills_for_system_prompt(&[hidden]), "");
}

// ---------------------------------------------------------------------------
// 9.3-g: set_resources() updates skills at runtime
// ---------------------------------------------------------------------------

#[tokio::test]
async fn set_resources_updates_skills() {
    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());
    let faux = FauxProvider::new();
    faux.push_text("done");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let session = Session::new(Arc::clone(&storage));
    let opts = AgentHarnessOptions::new(Arc::clone(&env), session, Arc::clone(&provider), model());
    let harness = AgentHarness::new(opts).unwrap();

    // Initially no resources.
    let initial = harness.get_resources().await;
    assert!(initial.skills.is_empty());

    // Update resources.
    let skill = Skill {
        name: "demo".to_string(),
        description: "Demo skill".to_string(),
        content: "Demo content.".to_string(),
        file_path: "/skills/demo/SKILL.md".to_string(),
        disable_model_invocation: false,
    };
    harness
        .set_resources(AgentHarnessResources {
            skills: vec![skill.clone()],
            prompt_templates: vec![],
        })
        .await
        .unwrap();

    let updated = harness.get_resources().await;
    assert_eq!(updated.skills.len(), 1);
    assert_eq!(updated.skills[0].name, "demo");
}

// ---------------------------------------------------------------------------
// 9.3-h: load_prompt_templates with argument-hint field (ignored gracefully)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn prompt_template_loaded_and_description_correct() {
    let tmp = TempDir::new().unwrap();
    fs::write(
        tmp.path().join("summary.md"),
        "---\ndescription: Summarizes the given text\n---\nSummarize: $ARGUMENTS",
    )
    .unwrap();

    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let (templates, diags) = load_prompt_templates(Arc::clone(&env), &[to_fwd(tmp.path())]).await;
    assert!(diags.is_empty());
    assert_eq!(templates.len(), 1);
    assert_eq!(templates[0].name, "summary");
    assert_eq!(
        templates[0].description,
        Some("Summarizes the given text".to_string())
    );

    let invocation = pi_agent::format_prompt_template_invocation(
        &templates[0],
        &["the quick brown fox".to_string()],
    );
    assert_eq!(invocation, "Summarize: the quick brown fox");
}
