//! Integration test: exercises the full public ExecutionEnv API.
use pi_agent::{ExecOptions, FileSystem, LocalExecutionEnv, Shell};

#[tokio::test]
async fn env_contract_write_read_list_exec() {
    let env = LocalExecutionEnv::new(std::env::temp_dir().to_str().unwrap());

    // create temp dir
    let dir = env
        .create_temp_dir("env-contract-")
        .await
        .expect("create_temp_dir");

    // write a file
    let file_path = format!("{}/hello.txt", dir);
    env.write_file(&file_path, b"hello from pirust\n", None)
        .await
        .expect("write_file");

    // read it back
    let content = env
        .read_text_file(&file_path, None)
        .await
        .expect("read_text_file");
    assert!(content.contains("hello from pirust"), "content: {content}");

    // list the dir
    let entries = env.list_dir(&dir, None).await.expect("list_dir");
    assert!(!entries.is_empty(), "dir should have at least one entry");

    // exec: cat the file (bash)
    let result = env
        .exec(&format!("cat '{}'", file_path), ExecOptions::default())
        .await;
    match result {
        Ok(output) => {
            assert!(
                output.stdout.contains("hello from pirust"),
                "exec output: {}",
                output.stdout
            );
        }
        Err(e) if e.code == pi_agent::ExecutionErrorCode::ShellUnavailable => {
            panic!("Shell not available on this machine — cannot run integration test: {e}");
        }
        Err(e) => panic!("exec failed: {e}"),
    }

    // cleanup
    env.remove(&dir, true, true).await.expect("remove");
}
