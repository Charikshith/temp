//! Print mode: run one prompt, print the result to stdout, exit.

use futures::future::BoxFuture;
use pi_agent::{
    AgentHarness, AgentHarnessError, AgentHarnessEvent, AgentHarnessOwnEvent, MemorySessionStorage,
    SubscriberFn,
};
use pi_ai::{AssistantMessage, Content};
use std::sync::Arc;

/// Run print mode: prompt the harness with `text`, print assistant output to stdout.
pub async fn run_print_mode(
    harness: &AgentHarness<Arc<MemorySessionStorage>>,
    text: &str,
) -> Result<(), String> {
    // Subscribe to events so we can stream tool call notifications to stderr.
    let subscriber: SubscriberFn = Arc::new(
        move |event: AgentHarnessEvent| -> BoxFuture<'static, Result<(), AgentHarnessError>> {
            Box::pin(async move {
                match event {
                    AgentHarnessEvent::Agent(agent_event) => {
                        use pi_agent::AgentEvent;
                        match agent_event {
                            AgentEvent::ToolExecutionStart { tool_name, .. } => {
                                eprintln!("[tool call: {}]", tool_name);
                            }
                            AgentEvent::ToolExecutionEnd {
                                tool_name,
                                is_error,
                                ..
                            } => {
                                if is_error {
                                    eprintln!("[tool error: {}]", tool_name);
                                } else {
                                    eprintln!("[tool done: {}]", tool_name);
                                }
                            }
                            _ => {}
                        }
                    }
                    AgentHarnessEvent::Own(AgentHarnessOwnEvent::Settled { .. }) => {
                        // run finished
                    }
                    _ => {}
                }
                Ok(())
            })
        },
    );

    let _sub_id = harness.subscribe(subscriber).await;

    let result = harness.prompt(text, &[]).await;

    match result {
        Ok(msg) => {
            // Print the final assistant message text to stdout
            let text = extract_text(&msg);
            if !text.is_empty() {
                println!("{}", text);
            }
            Ok(())
        }
        Err(e) => Err(format!("Prompt failed: {}", e)),
    }
}

/// Extract text from an AssistantMessage.
pub fn extract_text(msg: &AssistantMessage) -> String {
    msg.content
        .iter()
        .filter_map(|c| {
            if let Content::Text { text: t, .. } = c {
                Some(t.as_str())
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .join("")
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_agent::{
        AgentHarness, AgentHarnessOptions, LocalExecutionEnv, MemorySessionCreateOptions,
        MemorySessionRepo, SessionRepo,
    };
    use pi_ai::{FauxProvider, Model};
    use std::sync::Arc;

    fn test_model() -> Model {
        Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        }
    }

    async fn build_faux_harness(
        faux: Arc<FauxProvider>,
    ) -> AgentHarness<Arc<MemorySessionStorage>> {
        let td = tempfile::TempDir::new().unwrap();
        let env: Arc<dyn pi_agent::ExecutionEnv> =
            Arc::new(LocalExecutionEnv::new(td.path().to_str().unwrap()));
        let model = test_model();
        let repo = MemorySessionRepo::new();
        let session = repo
            .create(MemorySessionCreateOptions::default())
            .await
            .unwrap();
        let opts = AgentHarnessOptions::new(env, session, faux, model);
        AgentHarness::new(opts).unwrap()
    }

    #[tokio::test]
    async fn print_mode_faux_returns_text() {
        let faux = Arc::new(FauxProvider::new());
        faux.push_text("Hello from faux!");
        let harness = build_faux_harness(faux).await;

        // Run the harness directly and check the message
        let msg = harness.prompt("hi", &[]).await.unwrap();
        let text = extract_text(&msg);
        assert!(
            text.contains("Hello from faux!"),
            "Expected 'Hello from faux!' in text, got: {:?}",
            text
        );
    }

    #[tokio::test]
    async fn print_mode_no_error_on_simple_turn() {
        let faux = Arc::new(FauxProvider::new());
        faux.push_text("Simple reply");
        let harness = build_faux_harness(faux).await;

        let result = run_print_mode(&harness, "test prompt").await;
        assert!(result.is_ok(), "Expected Ok, got: {:?}", result);
    }
}
