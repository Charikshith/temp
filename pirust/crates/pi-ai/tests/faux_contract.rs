//! Integration test: exercise pi-ai's public API as an external consumer.

use pi_ai::{
    collect_result, Content, Context, FauxProvider, LlmProvider, Model, StopReason, StreamOptions,
    StreamRequest,
};

fn request() -> StreamRequest {
    StreamRequest {
        model: Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        },
        context: Context::default(),
        options: StreamOptions::default(),
    }
}

#[tokio::test]
async fn external_consumer_can_drive_faux_to_a_final_message() {
    let provider = FauxProvider::new();
    provider.push_text("integration ok");

    let stream = provider.stream(request()).await;
    let message = collect_result(stream).await.unwrap();

    assert_eq!(message.content, vec![Content::text("integration ok")]);
    assert_eq!(message.stop_reason, Some(StopReason::EndTurn));
}
