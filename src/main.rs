use anyhow::Result;
use jsonrpc_lite::{Error, JsonRpc};
use memory_0wo::Runtime;
use std::{
    io::{self, BufRead, Write},
    sync::mpsc,
    thread,
    time::Duration,
};

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--tools") {
        println!("{}", *memory_0wo::TOOLS);
        return Ok(());
    }
    let (tx, rx) = mpsc::sync_channel(16);
    thread::spawn(move || {
        for line in io::stdin().lock().lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut runtime = Runtime::default();
    let mut output = io::stdout().lock();
    loop {
        let packet = match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(line) => match JsonRpc::parse(&line) {
                Ok(request) => Some(request),
                Err(e) => {
                    let error = if e.is_syntax() || e.is_eof() {
                        Error::parse_error()
                    } else {
                        Error::invalid_request()
                    };
                    serde_json::to_writer(&mut output, &JsonRpc::error((), error))?;
                    writeln!(output)?;
                    continue;
                }
            },
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            Err(_) => break,
        };
        let shutdown = packet
            .as_ref()
            .is_some_and(|p| p.get_version() == Some("2.0") && p.get_method() == Some("shutdown"));
        for response in runtime.step(packet) {
            serde_json::to_writer(&mut output, &response)?;
            writeln!(output)?;
        }
        if shutdown {
            break;
        }
    }
    Ok(())
}
