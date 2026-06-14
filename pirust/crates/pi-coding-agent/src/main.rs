//! pi-coding-agent: CLI binary that wires together pi-agent + pi-ai + tools.

mod args;
mod bootstrap;
mod config_file;
mod interactive_mode;
mod print_mode;
mod tools;

use args::Args;
use bootstrap::build_harness;
use interactive_mode::run_interactive_mode;
use print_mode::run_print_mode;

#[tokio::main]
async fn main() {
    let args = Args::parse();

    let harness = match build_harness(&args).await {
        Ok(h) => h,
        Err(e) => {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    };

    if let Some(prompt) = &args.print {
        if let Err(e) = run_print_mode(&harness, prompt).await {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    } else {
        // Interactive TUI mode.
        if let Err(e) = run_interactive_mode(&harness).await {
            eprintln!("Error: {}", e);
            std::process::exit(1);
        }
    }
}
