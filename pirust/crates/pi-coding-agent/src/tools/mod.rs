//! Tool registry for pi-coding-agent.

use std::sync::Arc;

use pi_agent::{AgentTool, LocalExecutionEnv};

mod bash;
mod edit;
mod find;
mod grep;
mod ls;
mod read;
pub mod truncate;
mod write;

pub use bash::BashTool;
pub use edit::EditTool;
pub use find::FindTool;
pub use grep::GrepTool;
pub use ls::LsTool;
pub use read::ReadTool;
pub use write::WriteTool;

/// Build all 7 tools registered with their cwd.
pub fn build_tools(cwd: String) -> Vec<Arc<dyn AgentTool>> {
    let env = Arc::new(LocalExecutionEnv::new(&cwd));
    vec![
        Arc::new(ReadTool::new(Arc::clone(&env))),
        Arc::new(WriteTool::new(Arc::clone(&env))),
        Arc::new(EditTool::new(Arc::clone(&env))),
        Arc::new(BashTool::new(Arc::clone(&env))),
        Arc::new(LsTool::new(Arc::clone(&env))),
        Arc::new(GrepTool::new(Arc::clone(&env))),
        Arc::new(FindTool::new(Arc::clone(&env))),
    ]
}
