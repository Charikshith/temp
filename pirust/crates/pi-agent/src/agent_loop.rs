//! The core agent loop: prepare/execute/finalize pipeline, hooks, parallel execution.

use std::sync::Arc;

use futures::stream::FuturesUnordered;
use futures::StreamExt;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, Content, Context, LlmProvider, Model, StopReason,
    StreamOptions, StreamRequest, ToolCall, ToolResultMessage,
};
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::JoinHandle;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_util::sync::CancellationToken;

use crate::accumulator::MessageAccumulator;
use crate::types::{
    AfterToolCallContext, AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, AgentToolResult,
    AgentToolUpdateCallback, BeforeToolCallContext, ToolExecutionMode,
};

// ---------------------------------------------------------------------------
// Assistant streaming
// ---------------------------------------------------------------------------

/// Stream a single assistant turn: build the request, consume delta events,
/// reconstruct the partial for `message_update`, and return the final message
/// (authoritatively from the `Done` event).
async fn stream_assistant_response(
    context: &AgentContext,
    config: &AgentLoopConfig,
    model: &Model,
    options: &StreamOptions,
    provider: &Arc<dyn LlmProvider>,
    emit: &UnboundedSender<AgentEvent>,
) -> AssistantMessage {
    // Apply the optional context transform (port of pi's `transformContext`),
    // then convert the (possibly replaced) list to LLM-ready messages.
    let transformed = match &config.transform_context {
        Some(transform) => transform(context.messages.clone()).await,
        None => context.messages.clone(),
    };
    let llm_messages = (config.convert_to_llm)(&transformed);
    let tools = context.tools.iter().map(|t| t.schema()).collect();
    let llm_context = Context {
        system: Some(context.system_prompt.clone()),
        messages: llm_messages,
        tools,
    };
    let request = StreamRequest {
        model: model.clone(),
        context: llm_context,
        options: options.clone(),
    };

    let mut stream = provider.stream(request).await;
    let mut acc = MessageAccumulator::new();
    let mut started = false;
    let mut final_message: Option<AssistantMessage> = None;

    while let Some(event) = stream.next().await {
        match &event {
            AssistantMessageEvent::Start => {
                started = true;
                let _ = emit.send(AgentEvent::MessageStart {
                    message: AgentMessage::Assistant(acc.snapshot()),
                });
            }
            AssistantMessageEvent::Done { message } => {
                final_message = Some(message.clone());
                break;
            }
            AssistantMessageEvent::Error { message } => {
                final_message = Some(MessageAccumulator::new().into_error_message(message));
                break;
            }
            other => {
                acc.apply(other);
                if started {
                    let _ = emit.send(AgentEvent::MessageUpdate {
                        message: AgentMessage::Assistant(acc.snapshot()),
                        event: event.clone(),
                    });
                }
            }
        }
    }

    let message = final_message.unwrap_or_else(|| {
        let mut m = acc.snapshot();
        m.stop_reason = Some(StopReason::Error);
        m
    });

    if !started {
        let _ = emit.send(AgentEvent::MessageStart {
            message: AgentMessage::Assistant(message.clone()),
        });
    }
    let _ = emit.send(AgentEvent::MessageEnd {
        message: AgentMessage::Assistant(message.clone()),
    });
    message
}

// ---------------------------------------------------------------------------
// Batch outcome
// ---------------------------------------------------------------------------

/// Outcome of executing the tool calls from one assistant message.
struct ExecutedBatch {
    messages: Vec<ToolResultMessage>,
    terminate: bool,
}

// ---------------------------------------------------------------------------
// Pipeline: prepare / execute / finalize
// ---------------------------------------------------------------------------

/// A tool call that has been prepared and is ready to execute.
struct PreparedToolCall {
    tool_call: ToolCall,
    tool: Arc<dyn crate::tool::AgentTool>,
    args: serde_json::Value,
}

/// Either a tool call is ready to execute, or we already have an immediate (error) outcome.
enum Preparation {
    Prepared(PreparedToolCall),
    Immediate {
        tool_call: ToolCall,
        result: AgentToolResult,
        is_error: bool,
    },
}

/// The result of executing a (prepared) tool call.
struct ExecutedOutcome {
    result: AgentToolResult,
    is_error: bool,
}

/// The finalized outcome of a single tool call, ready to emit + build a message from.
struct FinalizedOutcome {
    tool_call: ToolCall,
    result: AgentToolResult,
    is_error: bool,
}

/// Port of `prepareToolCall`. Finds the tool, runs `before_tool_call` hook, honors cancel.
/// Returns `Preparation::Immediate` if the call should short-circuit (blocked/aborted/missing).
async fn prepare_tool_call(
    context: &AgentContext,
    assistant_message: &AssistantMessage,
    tc: &ToolCall,
    config: &AgentLoopConfig,
    cancel: &CancellationToken,
) -> Preparation {
    let tool = context.tools.iter().find(|t| t.name() == tc.name);
    let tool = match tool {
        None => {
            return Preparation::Immediate {
                tool_call: tc.clone(),
                result: AgentToolResult::error(format!("Tool {} not found", tc.name)),
                is_error: true,
            }
        }
        Some(t) => Arc::clone(t),
    };

    let args = tc.arguments.clone();

    if let Some(hook) = &config.before_tool_call {
        let ctx = BeforeToolCallContext {
            assistant_message: assistant_message.clone(),
            tool_call: tc.clone(),
            args: args.clone(),
        };
        let before_result = hook(ctx).await;
        if cancel.is_cancelled() {
            return Preparation::Immediate {
                tool_call: tc.clone(),
                result: AgentToolResult::error("Operation aborted"),
                is_error: true,
            };
        }
        if let Some(r) = before_result {
            if r.block {
                return Preparation::Immediate {
                    tool_call: tc.clone(),
                    result: AgentToolResult::error(
                        r.reason
                            .unwrap_or_else(|| "Tool execution was blocked".into()),
                    ),
                    is_error: true,
                };
            }
        }
    }

    if cancel.is_cancelled() {
        return Preparation::Immediate {
            tool_call: tc.clone(),
            result: AgentToolResult::error("Operation aborted"),
            is_error: true,
        };
    }

    Preparation::Prepared(PreparedToolCall {
        tool_call: tc.clone(),
        tool,
        args,
    })
}

/// Port of `executePreparedToolCall`. Calls `tool.execute`, routing updates to the event sink.
async fn execute_prepared(
    prepared: &PreparedToolCall,
    cancel: CancellationToken,
    emit: &UnboundedSender<AgentEvent>,
) -> ExecutedOutcome {
    let tool_call_id = prepared.tool_call.id.clone();
    let tool_name = prepared.tool_call.name.clone();
    let args_for_update = prepared.tool_call.arguments.clone();
    let emit_clone = emit.clone();

    let on_update: AgentToolUpdateCallback = Box::new(move |partial_result| {
        let _ = emit_clone.send(AgentEvent::ToolExecutionUpdate {
            tool_call_id: tool_call_id.clone(),
            tool_name: tool_name.clone(),
            args: args_for_update.clone(),
            partial_result,
        });
    });

    match prepared
        .tool
        .execute(
            &prepared.tool_call.id,
            prepared.args.clone(),
            cancel,
            &on_update,
        )
        .await
    {
        Ok(r) => ExecutedOutcome {
            result: r,
            is_error: false,
        },
        Err(e) => ExecutedOutcome {
            result: AgentToolResult::error(e.to_string()),
            is_error: true,
        },
    }
}

/// Port of `finalizeExecutedToolCall`. Runs `after_tool_call` hook; applies field-by-field merge.
async fn finalize_executed(
    prepared: &PreparedToolCall,
    executed: ExecutedOutcome,
    assistant_message: &AssistantMessage,
    config: &AgentLoopConfig,
) -> FinalizedOutcome {
    let mut result = executed.result;
    let mut is_error = executed.is_error;

    if let Some(hook) = &config.after_tool_call {
        let ctx = AfterToolCallContext {
            assistant_message: assistant_message.clone(),
            tool_call: prepared.tool_call.clone(),
            args: prepared.args.clone(),
            result: result.clone(),
            is_error,
        };
        match hook(ctx).await {
            Some(after) => {
                // field-by-field merge semantics (port of TS finalizeExecutedToolCall)
                if let Some(c) = after.content {
                    result.content = c;
                }
                if let Some(d) = after.details {
                    result.details = d;
                }
                if let Some(t) = after.terminate {
                    result.terminate = t;
                }
                if let Some(e) = after.is_error {
                    is_error = e;
                }
            }
            None => {
                // hook returned None → keep current result unchanged
            }
        }
    }

    FinalizedOutcome {
        tool_call: prepared.tool_call.clone(),
        result,
        is_error,
    }
}

// ---------------------------------------------------------------------------
// Helper: build ToolResultMessage + emit message_start / message_end
// ---------------------------------------------------------------------------

fn build_tool_result_message(finalized: &FinalizedOutcome) -> ToolResultMessage {
    ToolResultMessage {
        tool_call_id: finalized.tool_call.id.clone(),
        tool_name: finalized.tool_call.name.clone(),
        content: finalized.result.content.clone(),
        is_error: finalized.is_error,
        timestamp: None,
    }
}

fn emit_tool_execution_end(finalized: &FinalizedOutcome, emit: &UnboundedSender<AgentEvent>) {
    let _ = emit.send(AgentEvent::ToolExecutionEnd {
        tool_call_id: finalized.tool_call.id.clone(),
        tool_name: finalized.tool_call.name.clone(),
        result: finalized.result.clone(),
        is_error: finalized.is_error,
    });
}

fn emit_tool_result_message(trm: &ToolResultMessage, emit: &UnboundedSender<AgentEvent>) {
    let _ = emit.send(AgentEvent::MessageStart {
        message: AgentMessage::ToolResult(trm.clone()),
    });
    let _ = emit.send(AgentEvent::MessageEnd {
        message: AgentMessage::ToolResult(trm.clone()),
    });
}

fn should_terminate(finalized: &[FinalizedOutcome]) -> bool {
    !finalized.is_empty() && finalized.iter().all(|f| f.result.terminate)
}

// ---------------------------------------------------------------------------
// Sequential driver
// ---------------------------------------------------------------------------

/// Execute tool calls one at a time (prepare → execute → finalize in order).
async fn execute_tool_calls_sequential(
    context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[ToolCall],
    config: &AgentLoopConfig,
    cancel: &CancellationToken,
    emit: &UnboundedSender<AgentEvent>,
) -> ExecutedBatch {
    let mut messages = Vec::new();
    let mut finalized_all: Vec<FinalizedOutcome> = Vec::new();

    for tc in tool_calls {
        let _ = emit.send(AgentEvent::ToolExecutionStart {
            tool_call_id: tc.id.clone(),
            tool_name: tc.name.clone(),
            args: tc.arguments.clone(),
        });

        let prep = prepare_tool_call(context, assistant_message, tc, config, cancel).await;

        let finalized = match prep {
            Preparation::Immediate {
                tool_call,
                result,
                is_error,
            } => FinalizedOutcome {
                tool_call,
                result,
                is_error,
            },
            Preparation::Prepared(prepared) => {
                let executed = execute_prepared(&prepared, cancel.clone(), emit).await;
                finalize_executed(&prepared, executed, assistant_message, config).await
            }
        };

        emit_tool_execution_end(&finalized, emit);
        let trm = build_tool_result_message(&finalized);
        emit_tool_result_message(&trm, emit);

        messages.push(trm);
        finalized_all.push(finalized);

        if cancel.is_cancelled() {
            break;
        }
    }

    ExecutedBatch {
        terminate: should_terminate(&finalized_all),
        messages,
    }
}

// ---------------------------------------------------------------------------
// Parallel driver
// ---------------------------------------------------------------------------

/// Boxed future that resolves to (source_index, ExecutedOutcome), used in parallel execution.
type DeferredExecFuture =
    std::pin::Pin<Box<dyn futures::Future<Output = (usize, ExecutedOutcome)> + Send>>;

/// Execute tool calls: prepare sequentially, run concurrently, emit tool_execution_end
/// in COMPLETION order, emit tool-result messages in SOURCE order.
///
/// Ports `executeToolCallsParallel` from pi-agent-core lines ~451–516.
async fn execute_tool_calls_parallel(
    context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[ToolCall],
    config: &AgentLoopConfig,
    cancel: &CancellationToken,
    emit: &UnboundedSender<AgentEvent>,
) -> ExecutedBatch {
    // Prepare sequentially; execute Prepared calls concurrently via FuturesUnordered;
    // emit `tool_execution_end` in completion order (keyed by source index); then emit
    // tool-result messages reordered to source index. `entries` preserves source order,
    // with Deferred carrying the source index used to look up its finalized result.
    enum Entry {
        Immediate(FinalizedOutcome),
        Deferred(usize), // source index into `tool_calls` / key into `finalized_map`
    }

    let mut entries: Vec<Entry> = Vec::new();
    // (source_index, future) for prepared calls
    let mut deferred_tasks: Vec<(usize, DeferredExecFuture)> = Vec::new();

    for (i, tc) in tool_calls.iter().enumerate() {
        let _ = emit.send(AgentEvent::ToolExecutionStart {
            tool_call_id: tc.id.clone(),
            tool_name: tc.name.clone(),
            args: tc.arguments.clone(),
        });

        let prep = prepare_tool_call(context, assistant_message, tc, config, cancel).await;

        match prep {
            Preparation::Immediate {
                tool_call,
                result,
                is_error,
            } => {
                let finalized = FinalizedOutcome {
                    tool_call,
                    result,
                    is_error,
                };
                // Immediate: emit tool_execution_end now (sequential, like TS)
                emit_tool_execution_end(&finalized, emit);
                entries.push(Entry::Immediate(finalized));

                if cancel.is_cancelled() {
                    break;
                }
            }
            Preparation::Prepared(prepared) => {
                // Carry the SOURCE index `i` so the result can be reordered to source order.
                entries.push(Entry::Deferred(i));

                let cancel_clone = cancel.clone();
                let emit_clone = emit.clone();

                // Execute concurrently; finalize (incl. the borrowed after_tool_call hook)
                // runs after collection since &config is not 'static-movable into the future.
                let fut: DeferredExecFuture = Box::pin(async move {
                    let executed = execute_prepared(&prepared, cancel_clone, &emit_clone).await;
                    (i, executed)
                });
                deferred_tasks.push((i, fut));

                if cancel.is_cancelled() {
                    break;
                }
            }
        }
    }

    // Run deferred tasks concurrently using FuturesUnordered (completion order).
    // Collect (source_index, ExecutedOutcome) in completion order.
    let mut completion_order: Vec<(usize, ExecutedOutcome)> = Vec::new();
    {
        let mut unordered: FuturesUnordered<_> =
            deferred_tasks.into_iter().map(|(_, fut)| fut).collect();
        while let Some(result) = unordered.next().await {
            completion_order.push(result);
        }
    }

    // Finalize in completion order and emit tool_execution_end in that order.
    // We need source_index → finalized result map so we can then reorder to source order.
    let mut finalized_map: std::collections::HashMap<usize, FinalizedOutcome> =
        std::collections::HashMap::new();

    for (src_idx, executed) in completion_order {
        // Find the original tool call by source index.
        let tc = &tool_calls[src_idx];
        let args = tc.arguments.clone();
        // Reconstruct a minimal PreparedToolCall just for finalize_executed.
        // We already executed, so tool is only needed for args reference.
        // find the actual tool for finalize context
        let tool = context.tools.iter().find(|t| t.name() == tc.name).cloned();
        let prepared_for_finalize = PreparedToolCall {
            tool_call: tc.clone(),
            tool: tool.unwrap(), // safe: we wouldn't have a PreparedToolCall if tool was missing
            args,
        };
        let finalized =
            finalize_executed(&prepared_for_finalize, executed, assistant_message, config).await;
        // Emit tool_execution_end in completion order (matching TS)
        emit_tool_execution_end(&finalized, emit);
        finalized_map.insert(src_idx, finalized);
    }

    // Build messages in SOURCE order.
    let mut messages = Vec::new();
    let mut all_finalized_source_order: Vec<FinalizedOutcome> = Vec::new();

    for entry in entries {
        let finalized = match entry {
            Entry::Immediate(f) => f,
            // `src_idx` is the source index keyed into `finalized_map` above.
            Entry::Deferred(src_idx) => finalized_map.remove(&src_idx).unwrap(),
        };
        let trm = build_tool_result_message(&finalized);
        // Emit tool-result messages in SOURCE order (matching TS executeToolCallsParallel)
        emit_tool_result_message(&trm, emit);
        messages.push(trm);
        all_finalized_source_order.push(finalized);
    }

    ExecutedBatch {
        terminate: should_terminate(&all_finalized_source_order),
        messages,
    }
}

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------

/// Extract tool-call blocks from an assistant message, in source order.
fn extract_tool_calls(message: &AssistantMessage) -> Vec<ToolCall> {
    message
        .content
        .iter()
        .filter_map(|c| match c {
            Content::ToolCall(tc) => Some(tc.clone()),
            _ => None,
        })
        .collect()
}

/// Port of `executeToolCalls`: choose sequential if config says so OR any called tool requests it.
async fn execute_tool_calls(
    context: &AgentContext,
    assistant_message: &AssistantMessage,
    tool_calls: &[ToolCall],
    config: &AgentLoopConfig,
    cancel: &CancellationToken,
    emit: &UnboundedSender<AgentEvent>,
) -> ExecutedBatch {
    let has_sequential_tool = tool_calls.iter().any(|tc| {
        context
            .tools
            .iter()
            .find(|t| t.name() == tc.name)
            .and_then(|t| t.execution_mode())
            == Some(ToolExecutionMode::Sequential)
    });

    if config.tool_execution == ToolExecutionMode::Sequential || has_sequential_tool {
        execute_tool_calls_sequential(context, assistant_message, tool_calls, config, cancel, emit)
            .await
    } else {
        execute_tool_calls_parallel(context, assistant_message, tool_calls, config, cancel, emit)
            .await
    }
}

// ---------------------------------------------------------------------------
// Inner loop
// ---------------------------------------------------------------------------

/// Drain a queue-callback (steering / follow-up), returning `[]` when unset.
/// Ports the `(await config.getXMessages?.()) || []` idiom.
async fn poll_queue(cb: &Option<crate::types::MessageQueueFn>) -> Vec<AgentMessage> {
    match cb {
        Some(f) => f().await,
        None => Vec::new(),
    }
}

/// Main loop: the full outer/inner structure ported from pi-agent-core's
/// `runLoop` (agent-loop.ts 155–269).
///
/// - The steering queue is polled ONCE before the loop (the user may have typed
///   while the previous run was settling).
/// - The OUTER loop re-enters whenever follow-up messages arrive after the agent
///   would otherwise stop.
/// - The INNER loop runs while there are more tool calls OR pending (steering /
///   follow-up) messages to inject: it emits `turn_start` (skipping the very
///   first turn, whose `turn_start` was already emitted by `run_agent_loop`),
///   injects pending messages, streams an assistant turn, executes tool calls,
///   then re-polls steering.
async fn run_loop(
    context: &mut AgentContext,
    new_messages: &mut Vec<AgentMessage>,
    config: &AgentLoopConfig,
    provider: &Arc<dyn LlmProvider>,
    cancel: &CancellationToken,
    emit: &UnboundedSender<AgentEvent>,
) {
    let mut first_turn = true;
    // The model/options the loop uses for the CURRENT turn. `prepare_next_turn`
    // may swap these (and the context) before subsequent turns. Ports pi's
    // mutable `config.model`/`config.reasoning` + `currentContext` in runLoop.
    let mut current_model = config.model.clone();
    let mut current_options = config.options.clone();
    // Check for steering messages at start (user may have typed while waiting).
    let mut pending_messages: Vec<AgentMessage> = poll_queue(&config.get_steering_messages).await;

    // Outer loop: continues when queued follow-up messages arrive after the agent
    // would otherwise stop.
    loop {
        let mut has_more_tool_calls = true;

        // Inner loop: process tool calls and pending (steering) messages.
        while has_more_tool_calls || !pending_messages.is_empty() {
            if !first_turn {
                let _ = emit.send(AgentEvent::TurnStart);
            } else {
                first_turn = false;
            }

            // Inject pending messages before the next assistant response.
            if !pending_messages.is_empty() {
                for message in pending_messages.drain(..) {
                    let _ = emit.send(AgentEvent::MessageStart {
                        message: message.clone(),
                    });
                    let _ = emit.send(AgentEvent::MessageEnd {
                        message: message.clone(),
                    });
                    context.messages.push(message.clone());
                    new_messages.push(message);
                }
            }

            // Stream the assistant response for this turn (using the current,
            // possibly-swapped model/options).
            let message = stream_assistant_response(
                context,
                config,
                &current_model,
                &current_options,
                provider,
                emit,
            )
            .await;
            new_messages.push(AgentMessage::Assistant(message.clone()));

            if matches!(
                message.stop_reason,
                Some(StopReason::Error) | Some(StopReason::Aborted)
            ) {
                let _ = emit.send(AgentEvent::TurnEnd {
                    message: AgentMessage::Assistant(message),
                    tool_results: Vec::new(),
                });
                let _ = emit.send(AgentEvent::AgentEnd {
                    messages: new_messages.clone(),
                });
                return;
            }

            // Check for tool calls.
            let tool_calls = extract_tool_calls(&message);
            let mut tool_results = Vec::new();

            if tool_calls.is_empty() {
                has_more_tool_calls = false;
            } else {
                let batch =
                    execute_tool_calls(context, &message, &tool_calls, config, cancel, emit).await;
                has_more_tool_calls = !batch.terminate;
                for trm in batch.messages {
                    context.messages.push(AgentMessage::ToolResult(trm.clone()));
                    new_messages.push(AgentMessage::ToolResult(trm.clone()));
                    tool_results.push(trm);
                }
            }

            let _ = emit.send(AgentEvent::TurnEnd {
                message: AgentMessage::Assistant(message),
                tool_results,
            });

            // Port of pi's runLoop:220-239. After `turn_end`, give the harness a
            // chance to swap the model/thinking/context for subsequent turns
            // (e.g. a mid-run `set_model`). `None` keeps the current values.
            if let Some(prepare) = &config.prepare_next_turn {
                if let Some(update) = prepare().await {
                    if let Some(new_context) = update.context {
                        *context = new_context;
                    }
                    if let Some(new_model) = update.model {
                        current_model = new_model;
                    }
                    if let Some(level) = update.thinking_level {
                        current_options.thinking_level = level;
                    }
                }
            }

            // A cancelled run stops cleanly: no further tool turns, no steering
            // re-poll, and the follow-up poll below is skipped too.
            if cancel.is_cancelled() {
                pending_messages.clear();
                break;
            }

            // Re-poll steering for messages typed during this turn.
            pending_messages = poll_queue(&config.get_steering_messages).await;
        }

        // The agent would stop here. Check for follow-up messages (unless cancelled).
        if cancel.is_cancelled() {
            break;
        }
        let follow_up_messages = poll_queue(&config.get_follow_up_messages).await;
        if !follow_up_messages.is_empty() {
            // Set as pending so the inner loop processes them.
            pending_messages = follow_up_messages;
            continue;
        }

        // No more messages, exit.
        break;
    }

    let _ = emit.send(AgentEvent::AgentEnd {
        messages: new_messages.clone(),
    });
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Run the agent loop from a set of prompt messages. Emits events through `emit`
/// and returns the messages produced during this run (prompts + assistant/tool results).
pub async fn run_agent_loop(
    prompts: Vec<AgentMessage>,
    mut context: AgentContext,
    config: AgentLoopConfig,
    provider: Arc<dyn LlmProvider>,
    cancel: CancellationToken,
    emit: UnboundedSender<AgentEvent>,
) -> Vec<AgentMessage> {
    let mut new_messages: Vec<AgentMessage> = prompts.clone();
    context.messages.extend(prompts.iter().cloned());

    let _ = emit.send(AgentEvent::AgentStart);
    let _ = emit.send(AgentEvent::TurnStart);
    for prompt in &prompts {
        let _ = emit.send(AgentEvent::MessageStart {
            message: prompt.clone(),
        });
        let _ = emit.send(AgentEvent::MessageEnd {
            message: prompt.clone(),
        });
    }

    run_loop(
        &mut context,
        &mut new_messages,
        &config,
        &provider,
        &cancel,
        &emit,
    )
    .await;

    new_messages
}

/// Handle to a running agent loop: a stream of events plus the final messages.
pub struct AgentRun {
    /// Live stream of `AgentEvent`s.
    pub events: UnboundedReceiverStream<AgentEvent>,
    handle: JoinHandle<Vec<AgentMessage>>,
}

impl AgentRun {
    /// Await the loop's completion and return the produced messages.
    pub async fn result(self) -> Vec<AgentMessage> {
        self.handle.await.unwrap_or_default()
    }
}

/// Start an agent loop, returning a handle to its event stream and final result.
/// Events are buffered (unbounded), so the loop runs to completion whether or not
/// the caller drains `events`.
pub fn agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    provider: Arc<dyn LlmProvider>,
    cancel: CancellationToken,
) -> AgentRun {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let handle = tokio::spawn(async move {
        run_agent_loop(prompts, context, config, provider, cancel, tx).await
    });
    AgentRun {
        events: UnboundedReceiverStream::new(rx),
        handle,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{Content, FauxProvider, Model};
    use serde_json::json;
    use tokio::sync::mpsc;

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

    #[tokio::test]
    async fn streams_text_turn_and_returns_final_message() {
        let faux = FauxProvider::new();
        faux.push_text("hello world");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let context = AgentContext::new("sys");
        let config = AgentLoopConfig::new(model());
        let (tx, mut rx) = mpsc::unbounded_channel();

        let message = stream_assistant_response(
            &context,
            &config,
            &config.model,
            &config.options,
            &provider,
            &tx,
        )
        .await;
        assert_eq!(message.content, vec![Content::text("hello world")]);
        assert_eq!(message.stop_reason, Some(StopReason::EndTurn));

        let mut events = vec![];
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert!(matches!(
            events.first(),
            Some(AgentEvent::MessageStart { .. })
        ));
        assert!(matches!(events.last(), Some(AgentEvent::MessageEnd { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, AgentEvent::MessageUpdate { .. })));
    }

    #[tokio::test]
    async fn streams_tool_call_turn() {
        let faux = FauxProvider::new();
        faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let context = AgentContext::new("sys");
        let config = AgentLoopConfig::new(model());
        let (tx, _rx) = mpsc::unbounded_channel();

        let message = stream_assistant_response(
            &context,
            &config,
            &config.model,
            &config.options,
            &provider,
            &tx,
        )
        .await;
        assert_eq!(message.stop_reason, Some(StopReason::ToolUse));
        match &message.content[0] {
            Content::ToolCall(tc) => assert_eq!(tc.name, "echo"),
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    use crate::tool::AgentTool;
    use crate::types::{
        AfterToolCallResult, AgentToolUpdateCallback, BeforeToolCallResult, ToolError,
        ToolExecutionMode,
    };
    use async_trait::async_trait;
    use pi_ai::ToolSchema;

    struct EchoTool;
    #[async_trait]
    impl AgentTool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema {
                name: "echo".into(),
                description: "echo".into(),
                parameters: json!({ "type": "object" }),
            }
        }
        async fn execute(
            &self,
            _id: &str,
            args: serde_json::Value,
            _cancel: CancellationToken,
            _on_update: &AgentToolUpdateCallback,
        ) -> Result<AgentToolResult, ToolError> {
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
            Ok(AgentToolResult {
                content: vec![Content::text(format!("echo: {text}"))],
                details: serde_json::Value::Null,
                terminate: false,
            })
        }
    }

    struct StopTool;
    #[async_trait]
    impl AgentTool for StopTool {
        fn name(&self) -> &str {
            "stop"
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema {
                name: "stop".into(),
                description: "stops".into(),
                parameters: json!({ "type": "object" }),
            }
        }
        async fn execute(
            &self,
            _id: &str,
            _args: serde_json::Value,
            _cancel: CancellationToken,
            _on_update: &AgentToolUpdateCallback,
        ) -> Result<AgentToolResult, ToolError> {
            Ok(AgentToolResult {
                content: vec![Content::text("stopped")],
                details: serde_json::Value::Null,
                terminate: true,
            })
        }
    }

    /// A tool that forces sequential execution mode.
    struct SeqTool;
    #[async_trait]
    impl AgentTool for SeqTool {
        fn name(&self) -> &str {
            "seq"
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema {
                name: "seq".into(),
                description: "sequential only".into(),
                parameters: json!({ "type": "object" }),
            }
        }
        fn execution_mode(&self) -> Option<ToolExecutionMode> {
            Some(ToolExecutionMode::Sequential)
        }
        async fn execute(
            &self,
            _id: &str,
            args: serde_json::Value,
            _cancel: CancellationToken,
            _on_update: &AgentToolUpdateCallback,
        ) -> Result<AgentToolResult, ToolError> {
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("seq");
            Ok(AgentToolResult {
                content: vec![Content::text(format!("seq: {text}"))],
                details: serde_json::Value::Null,
                terminate: false,
            })
        }
    }

    fn ctx_with_echo() -> AgentContext {
        let mut ctx = AgentContext::new("sys");
        ctx.tools.push(Arc::new(EchoTool));
        ctx
    }

    fn tool_call(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: args,
            thought_signature: None,
        }
    }

    fn make_assistant_message() -> AssistantMessage {
        AssistantMessage {
            content: vec![],
            model: None,
            provider: None,
            usage: Default::default(),
            stop_reason: None,
            timestamp: None,
        }
    }

    // --- Task 3.3 tests: hooks ---

    #[tokio::test]
    async fn before_hook_blocking_prevents_tool_execution() {
        let ctx = ctx_with_echo();
        let calls = vec![tool_call("c1", "echo", json!({ "text": "hi" }))];
        let (tx, _rx) = mpsc::unbounded_channel();

        let mut config = AgentLoopConfig::new(model());
        config.before_tool_call = Some(Box::new(|_ctx| {
            Box::pin(async {
                Some(BeforeToolCallResult {
                    block: true,
                    reason: Some("blocked by test".into()),
                })
            })
        }));

        let assistant_msg = make_assistant_message();
        let batch = execute_tool_calls_sequential(
            &ctx,
            &assistant_msg,
            &calls,
            &config,
            &CancellationToken::new(),
            &tx,
        )
        .await;

        assert_eq!(batch.messages.len(), 1);
        assert!(batch.messages[0].is_error);
        // content should contain the reason
        let content_text = batch.messages[0]
            .content
            .iter()
            .filter_map(|c| match c {
                Content::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        assert!(
            content_text.contains("blocked by test"),
            "reason not in content: {content_text}"
        );
    }

    #[tokio::test]
    async fn after_hook_can_patch_content() {
        let ctx = ctx_with_echo();
        let calls = vec![tool_call("c1", "echo", json!({ "text": "hi" }))];
        let (tx, _rx) = mpsc::unbounded_channel();

        let mut config = AgentLoopConfig::new(model());
        config.after_tool_call = Some(Box::new(|_ctx| {
            Box::pin(async {
                Some(AfterToolCallResult {
                    content: Some(vec![Content::text("patched")]),
                    ..Default::default()
                })
            })
        }));

        let assistant_msg = make_assistant_message();
        let batch = execute_tool_calls_sequential(
            &ctx,
            &assistant_msg,
            &calls,
            &config,
            &CancellationToken::new(),
            &tx,
        )
        .await;

        assert_eq!(batch.messages.len(), 1);
        assert_eq!(batch.messages[0].content, vec![Content::text("patched")]);
    }

    #[tokio::test]
    async fn after_hook_can_patch_is_error_and_terminate() {
        let ctx = ctx_with_echo();
        let calls = vec![tool_call("c1", "echo", json!({ "text": "hi" }))];
        let (tx, _rx) = mpsc::unbounded_channel();

        let mut config = AgentLoopConfig::new(model());
        config.after_tool_call = Some(Box::new(|_ctx| {
            Box::pin(async {
                Some(AfterToolCallResult {
                    is_error: Some(true),
                    terminate: Some(true),
                    ..Default::default()
                })
            })
        }));

        let assistant_msg = make_assistant_message();
        let batch = execute_tool_calls_sequential(
            &ctx,
            &assistant_msg,
            &calls,
            &config,
            &CancellationToken::new(),
            &tx,
        )
        .await;

        assert_eq!(batch.messages.len(), 1);
        assert!(batch.messages[0].is_error);
        assert!(batch.terminate);
    }

    #[tokio::test]
    async fn executes_known_tool() {
        let ctx = ctx_with_echo();
        let calls = vec![tool_call("c1", "echo", json!({ "text": "hi" }))];
        let (tx, _rx) = mpsc::unbounded_channel();
        let assistant_msg = make_assistant_message();
        let batch = execute_tool_calls_sequential(
            &ctx,
            &assistant_msg,
            &calls,
            &AgentLoopConfig::new(model()),
            &CancellationToken::new(),
            &tx,
        )
        .await;
        assert_eq!(batch.messages.len(), 1);
        assert!(!batch.messages[0].is_error);
        assert_eq!(batch.messages[0].content, vec![Content::text("echo: hi")]);
        assert!(!batch.terminate);
    }

    #[tokio::test]
    async fn missing_tool_yields_error_result() {
        let ctx = AgentContext::new("sys");
        let calls = vec![tool_call("c1", "ghost", json!({}))];
        let (tx, _rx) = mpsc::unbounded_channel();
        let assistant_msg = make_assistant_message();
        let batch = execute_tool_calls_sequential(
            &ctx,
            &assistant_msg,
            &calls,
            &AgentLoopConfig::new(model()),
            &CancellationToken::new(),
            &tx,
        )
        .await;
        assert_eq!(batch.messages.len(), 1);
        assert!(batch.messages[0].is_error);
    }

    #[tokio::test]
    async fn cancelled_token_aborts_after_first_call() {
        let ctx = ctx_with_echo();
        let calls = vec![
            tool_call("c1", "echo", json!({ "text": "a" })),
            tool_call("c2", "echo", json!({ "text": "b" })),
        ];
        let cancel = CancellationToken::new();
        cancel.cancel();
        let (tx, _rx) = mpsc::unbounded_channel();
        let assistant_msg = make_assistant_message();
        let batch = execute_tool_calls_sequential(
            &ctx,
            &assistant_msg,
            &calls,
            &AgentLoopConfig::new(model()),
            &cancel,
            &tx,
        )
        .await;
        assert_eq!(
            batch.messages.len(),
            1,
            "should break after first call when cancelled"
        );
        assert!(batch.messages[0].is_error);
    }

    fn drain(rx: &mut mpsc::UnboundedReceiver<AgentEvent>) -> Vec<AgentEvent> {
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        events
    }

    #[tokio::test]
    async fn text_only_run_emits_lifecycle_and_stops() {
        let faux = FauxProvider::new();
        faux.push_text("done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("hi")],
            AgentContext::new("sys"),
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user prompt + one assistant message
        assert_eq!(messages.len(), 2);
        let events = drain(&mut rx);
        assert_eq!(events.first(), Some(&AgentEvent::AgentStart));
        assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            1,
            "single turn for a text-only run"
        );
    }

    #[tokio::test]
    async fn tool_call_run_executes_then_continues() {
        let faux = FauxProvider::new();
        faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
        faux.push_text("all done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("please echo")],
            ctx_with_echo(),
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user prompt, assistant(toolcall), toolResult, assistant("all done")
        assert_eq!(messages.len(), 4);
        assert!(matches!(messages[1], AgentMessage::Assistant(_)));
        assert!(matches!(messages[2], AgentMessage::ToolResult(_)));
        assert!(matches!(messages[3], AgentMessage::Assistant(_)));

        let events = drain(&mut rx);
        assert!(events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecutionStart { .. })));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::ToolExecutionEnd {
                is_error: false,
                ..
            }
        )));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            2,
            "two turns: tool call turn + follow-up text turn"
        );
    }

    #[tokio::test]
    async fn aborted_stop_reason_ends_run() {
        let faux = FauxProvider::new();
        // A turn whose Done message is marked aborted (e.g. provider honored cancellation).
        faux.push_turn(vec![
            AssistantMessageEvent::Start,
            AssistantMessageEvent::Done {
                message: AssistantMessage {
                    content: vec![Content::text("partial")],
                    model: None,
                    provider: Some("faux".into()),
                    usage: Default::default(),
                    stop_reason: Some(StopReason::Aborted),
                    timestamp: None,
                },
            },
        ]);
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let _ = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            AgentContext::new("sys"),
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        let events = drain(&mut rx);
        assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
        // no tool execution happened
        assert!(!events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecutionStart { .. })));
    }

    #[tokio::test]
    async fn terminating_tool_stops_after_one_turn() {
        let faux = FauxProvider::new();
        faux.push_tool_call("c1", "stop", json!({}));
        // NOTE: deliberately no follow-up turn queued — if the loop wrongly continued,
        // it would hit the empty faux queue and emit an Error event.
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let mut ctx = AgentContext::new("sys");
        ctx.tools.push(Arc::new(StopTool));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            ctx,
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user prompt, assistant(toolcall), toolResult -> 3 messages, no second assistant turn
        assert_eq!(messages.len(), 3);
        let events = drain(&mut rx);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            1
        );
    }

    // --- Task 3.4 tests: parallel execution ---

    #[tokio::test]
    async fn parallel_two_echo_tools_produces_source_ordered_results() {
        let faux = FauxProvider::new();
        // One assistant message with two tool calls
        use pi_ai::AssistantMessageEvent as AME;
        faux.push_turn(vec![
            AME::Start,
            AME::ToolCallStart {
                index: 0,
                id: "c1".into(),
                name: "echo".into(),
            },
            AME::ToolCallDelta {
                index: 0,
                args_delta: r#"{"text":"first"}"#.into(),
            },
            AME::ToolCallStart {
                index: 1,
                id: "c2".into(),
                name: "echo".into(),
            },
            AME::ToolCallDelta {
                index: 1,
                args_delta: r#"{"text":"second"}"#.into(),
            },
            AME::Done {
                message: AssistantMessage {
                    content: vec![
                        Content::ToolCall(ToolCall {
                            id: "c1".into(),
                            name: "echo".into(),
                            arguments: json!({ "text": "first" }),
                            thought_signature: None,
                        }),
                        Content::ToolCall(ToolCall {
                            id: "c2".into(),
                            name: "echo".into(),
                            arguments: json!({ "text": "second" }),
                            thought_signature: None,
                        }),
                    ],
                    model: None,
                    provider: Some("faux".into()),
                    usage: Default::default(),
                    stop_reason: Some(StopReason::ToolUse),
                    timestamp: None,
                },
            },
        ]);
        faux.push_text("done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            ctx_with_echo(),
            AgentLoopConfig::new(model()), // default: Parallel
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user, assistant(2 tool calls), toolResult(c1), toolResult(c2), assistant(done)
        assert_eq!(messages.len(), 5);

        // tool results are in source order
        match &messages[2] {
            AgentMessage::ToolResult(trm) => assert_eq!(trm.tool_call_id, "c1"),
            other => panic!("expected ToolResult, got {other:?}"),
        }
        match &messages[3] {
            AgentMessage::ToolResult(trm) => assert_eq!(trm.tool_call_id, "c2"),
            other => panic!("expected ToolResult, got {other:?}"),
        }

        let events = drain(&mut rx);
        // Both tool executions end events should be present
        let end_events: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, AgentEvent::ToolExecutionEnd { .. }))
            .collect();
        assert_eq!(end_events.len(), 2);
    }

    #[tokio::test]
    async fn parallel_immediate_before_deferred_keeps_source_order() {
        // Regression: a missing tool (Immediate outcome) FIRST, then a real echo
        // (Deferred outcome) SECOND. The parallel reindex must key by SOURCE index,
        // not the deferred-only position, or the echo result gets mis-slotted/panics.
        let ctx = ctx_with_echo();
        let calls = vec![
            tool_call("c1", "ghost", json!({})), // missing -> Immediate
            tool_call("c2", "echo", json!({ "text": "real" })), // present -> Deferred
        ];
        let (tx, _rx) = mpsc::unbounded_channel();
        let assistant_msg = make_assistant_message();

        let batch = execute_tool_calls(
            &ctx,
            &assistant_msg,
            &calls,
            &AgentLoopConfig::new(model()), // default: Parallel
            &CancellationToken::new(),
            &tx,
        )
        .await;

        assert_eq!(batch.messages.len(), 2);
        // Source order: ghost-error first, echo result second.
        assert_eq!(batch.messages[0].tool_call_id, "c1");
        assert!(
            batch.messages[0].is_error,
            "ghost should be an error result"
        );
        assert_eq!(batch.messages[1].tool_call_id, "c2");
        assert!(!batch.messages[1].is_error);
        // The echo result must NOT be mis-slotted into the ghost position.
        assert_eq!(batch.messages[1].content, vec![Content::text("echo: real")]);
    }

    #[tokio::test]
    async fn per_tool_sequential_mode_forces_sequential_path() {
        // SeqTool has execution_mode() = Some(Sequential).
        // Even with config.tool_execution = Parallel (default), the dispatcher
        // should pick sequential when any called tool requests it.
        let faux = FauxProvider::new();
        faux.push_turn(vec![
            AssistantMessageEvent::Start,
            AssistantMessageEvent::Done {
                message: AssistantMessage {
                    content: vec![
                        Content::ToolCall(ToolCall {
                            id: "c1".into(),
                            name: "echo".into(),
                            arguments: json!({ "text": "a" }),
                            thought_signature: None,
                        }),
                        Content::ToolCall(ToolCall {
                            id: "c2".into(),
                            name: "seq".into(),
                            arguments: json!({ "text": "b" }),
                            thought_signature: None,
                        }),
                    ],
                    model: None,
                    provider: Some("faux".into()),
                    usage: Default::default(),
                    stop_reason: Some(StopReason::ToolUse),
                    timestamp: None,
                },
            },
        ]);
        faux.push_text("done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let mut ctx = AgentContext::new("sys");
        ctx.tools.push(Arc::new(EchoTool));
        ctx.tools.push(Arc::new(SeqTool));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            ctx,
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user, assistant, toolResult(c1=echo), toolResult(c2=seq), assistant(done)
        assert_eq!(messages.len(), 5);
        match &messages[2] {
            AgentMessage::ToolResult(trm) => {
                assert_eq!(trm.tool_call_id, "c1");
                assert_eq!(trm.content, vec![Content::text("echo: a")]);
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }
        match &messages[3] {
            AgentMessage::ToolResult(trm) => {
                assert_eq!(trm.tool_call_id, "c2");
                assert_eq!(trm.content, vec![Content::text("seq: b")]);
            }
            other => panic!("expected ToolResult, got {other:?}"),
        }
        let _ = drain(&mut rx);
    }

    #[tokio::test]
    async fn config_sequential_mode_honored() {
        let faux = FauxProvider::new();
        faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
        faux.push_text("done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let mut config = AgentLoopConfig::new(model());
        config.tool_execution = ToolExecutionMode::Sequential;

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            ctx_with_echo(),
            config,
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        assert_eq!(messages.len(), 4);
        let _ = drain(&mut rx);
    }

    // --- Task 4.2 tests: steering / follow-up queues ---

    use std::sync::Mutex as StdMutex;

    /// Build a `MessageQueueFn` that returns each queued batch in order, then `[]`.
    /// Each outer Vec is one poll's worth of messages.
    fn scripted_queue(batches: Vec<Vec<AgentMessage>>) -> crate::types::MessageQueueFn {
        let state = Arc::new(StdMutex::new(std::collections::VecDeque::from(batches)));
        Box::new(move || {
            let state = Arc::clone(&state);
            Box::pin(async move {
                let next = state.lock().unwrap().pop_front();
                next.unwrap_or_default()
            })
        })
    }

    #[tokio::test]
    async fn steering_message_injected_before_next_turn() {
        // First assistant turn is a tool call (so the loop will run a second turn);
        // a steering message is queued to arrive on the FIRST post-turn poll, then empty.
        let faux = FauxProvider::new();
        faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
        faux.push_text("after steering");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let mut config = AgentLoopConfig::new(model());
        // Pre-loop poll returns [], first post-turn poll returns the steer, then [].
        config.get_steering_messages = Some(scripted_queue(vec![
            vec![],
            vec![AgentMessage::user_text("steer: focus here")],
        ]));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            ctx_with_echo(),
            config,
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user, assistant(tool call), toolResult, steer(user), assistant(text)
        assert_eq!(messages.len(), 5);
        // The steered user message lands BEFORE the follow-up assistant turn.
        match &messages[3] {
            AgentMessage::User(u) => {
                assert_eq!(u.content, vec![Content::text("steer: focus here")]);
            }
            other => panic!("expected steered user message at index 3, got {other:?}"),
        }
        assert!(matches!(messages[4], AgentMessage::Assistant(_)));

        // The steered message must produce a message_start emitted between the two
        // assistant turns (i.e. after the tool result, before "after steering").
        let events = drain(&mut rx);
        let steer_start_idx = events.iter().position(|e| {
            matches!(e, AgentEvent::MessageStart { message: AgentMessage::User(u) }
                if u.content == vec![Content::text("steer: focus here")])
        });
        assert!(
            steer_start_idx.is_some(),
            "expected a message_start for the steered message"
        );
    }

    #[tokio::test]
    async fn follow_up_triggers_extra_turn_after_agent_would_stop() {
        // A single plain text turn would normally stop the agent. A follow-up
        // queued for the first post-stop poll forces one more turn.
        let faux = FauxProvider::new();
        faux.push_text("first answer");
        faux.push_text("second answer");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let mut config = AgentLoopConfig::new(model());
        config.get_follow_up_messages = Some(scripted_queue(vec![vec![AgentMessage::user_text(
            "follow up please",
        )]]));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            AgentContext::new("sys"),
            config,
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user, assistant(first), follow-up(user), assistant(second)
        assert_eq!(messages.len(), 4);
        match &messages[2] {
            AgentMessage::User(u) => assert_eq!(u.content, vec![Content::text("follow up please")]),
            other => panic!("expected follow-up user message, got {other:?}"),
        }
        assert!(matches!(messages[3], AgentMessage::Assistant(_)));

        let events = drain(&mut rx);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            2,
            "follow-up should drive a second turn"
        );
    }

    #[tokio::test]
    async fn no_queue_callbacks_behaves_like_phase_two() {
        // Sanity: with both callbacks None, a plain text turn stops after one turn.
        let faux = FauxProvider::new();
        faux.push_text("done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("hi")],
            AgentContext::new("sys"),
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        assert_eq!(messages.len(), 2);
        let events = drain(&mut rx);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn terminate_true_in_parallel_batch_stops_loop() {
        let faux = FauxProvider::new();
        // Two tool calls in one turn, one of which sets terminate
        faux.push_turn(vec![
            AssistantMessageEvent::Start,
            AssistantMessageEvent::Done {
                message: AssistantMessage {
                    content: vec![
                        Content::ToolCall(ToolCall {
                            id: "c1".into(),
                            name: "stop".into(),
                            arguments: json!({}),
                            thought_signature: None,
                        }),
                        Content::ToolCall(ToolCall {
                            id: "c2".into(),
                            name: "stop".into(),
                            arguments: json!({}),
                            thought_signature: None,
                        }),
                    ],
                    model: None,
                    provider: Some("faux".into()),
                    usage: Default::default(),
                    stop_reason: Some(StopReason::ToolUse),
                    timestamp: None,
                },
            },
        ]);
        // No second turn queued. If loop wrongly continues, empty queue → error.
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let mut ctx = AgentContext::new("sys");
        ctx.tools.push(Arc::new(StopTool));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![AgentMessage::user_text("go")],
            ctx,
            AgentLoopConfig::new(model()), // Parallel
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user, assistant(2 stop calls), toolResult, toolResult → 4 messages
        assert_eq!(messages.len(), 4);
        let events = drain(&mut rx);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            1,
            "loop must stop after terminate batch"
        );
    }
}
