//! Provider request-hook wrapper — the Rust analog of pi's `createStreamFn`.
//!
//! Wraps an inner [`LlmProvider`]. On each `stream`, it snapshots the harness
//! stream options, fires the `before_provider_request` hook (applying the returned
//! patch), then delegates to the inner provider.
//!
//! Faux-provider limitation (documented): the Rust `pi-ai` `StreamOptions` has no
//! transport/header/metadata plumbing, and the faux provider exposes no request
//! payload or HTTP response. So:
//!   - `before_provider_request` fires faithfully and its patch is applied to the
//!     harness `AgentHarnessStreamOptions` snapshot, but those fields do not flow
//!     into the inner faux request (no-op effect on the wire);
//!   - `before_provider_payload` / `after_provider_response` plumbing is present
//!     but only fires meaningfully with a real provider (Phase: `ai` port).

use std::sync::Arc;

use async_trait::async_trait;
use pi_ai::{EventStream, LlmProvider, StreamRequest};

use crate::harness::session::SessionStorage;

use super::types::AgentHarnessOwnEvent;
use super::HarnessShared;

/// A provider that applies the harness `before_provider_request` hook before
/// delegating to `inner`. Ports `createStreamFn`.
pub(crate) struct ProviderRequestHookWrapper<S: SessionStorage> {
    inner: Arc<dyn LlmProvider>,
    shared: Arc<HarnessShared<S>>,
}

impl<S: SessionStorage> ProviderRequestHookWrapper<S> {
    pub(crate) fn new(inner: Arc<dyn LlmProvider>, shared: Arc<HarnessShared<S>>) -> Self {
        ProviderRequestHookWrapper { inner, shared }
    }
}

#[async_trait]
impl<S: SessionStorage + 'static> LlmProvider for ProviderRequestHookWrapper<S> {
    async fn stream(&self, request: StreamRequest) -> EventStream {
        // Read the per-run stream-option snapshot + session id (set at run start).
        let (stream_options, session_id) = {
            let state = self.shared.state_lock().await;
            (
                state.run_stream_options.clone(),
                state.run_session_id.clone(),
            )
        };

        // Fire `before_provider_request`. Its patch is applied to the snapshot;
        // the result is currently inert on the wire (see module note), but the
        // event/hook contract is honored.
        let _patched = match self
            .shared
            .emit_hook(AgentHarnessOwnEvent::BeforeProviderRequest {
                model: request.model.clone(),
                session_id,
                stream_options: stream_options.clone(),
            })
            .await
        {
            Ok(Some(super::types::HarnessEventResult::BeforeProviderRequest(r))) => {
                match r.stream_options {
                    Some(patch) => stream_options.apply_patch(&patch),
                    None => stream_options,
                }
            }
            // A hook error is swallowed here (the loop would otherwise have no way
            // to surface it through the streaming contract); the un-patched options
            // are used. Recorded as a deviation vs pi (which throws). Faux-era only.
            _ => stream_options,
        };

        // NOTE(faux): `before_provider_payload` / `after_provider_response` have no
        // payload/response to operate on under the faux provider, so they are not
        // fired here. The plumbing lives at the harness emit surface and will be
        // driven once a real provider streams payloads/responses.

        self.inner.stream(request).await
    }
}
