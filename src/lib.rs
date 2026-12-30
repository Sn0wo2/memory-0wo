mod config;
mod history;
mod memory;
mod retrieval;
mod tasks;
mod tools;
pub use tools::TOOLS;

use anyhow::{Result, ensure};
use config::{Caller, Config};
use history::Source;
pub use jsonrpc_lite::JsonRpc;
use jsonrpc_lite::{Error as RpcError, Id};
use memory::Memory;
use retrieval::Index;
use serde::Deserialize;
use serde_json::{Value as V, json};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Instant,
};
use tasks::{Role, Task};

#[derive(Default, Deserialize)]
#[serde(default)]
struct Request<'a> {
    #[serde(alias = "sessionID")]
    source: &'a str,
    #[serde(alias = "project")]
    scope: &'a str,
    caller: Caller,
    input: &'a str,
}

struct Build {
    worker: thread::JoinHandle<Result<Index>>,
    cancel: Arc<AtomicBool>,
    request: Id,
    generation: u64,
}

struct Core {
    config: Config,
    snapshots: HashMap<String, (String, String, String)>,
    validators: HashMap<&'static str, jsonschema::Validator>,
    memory: Memory,
    headers: HashMap<String, Source>,
    messages: BTreeMap<String, Arc<Vec<V>>>,
    sources: memory::Sources,
    source_changes: std::collections::HashSet<String>,
    tasks: HashMap<String, Task>,
    index: Option<Index>,
    building: Option<Build>,
    waiting: Vec<(Id, &'static str, V)>,
    generation: u64,
    indexed: u64,
    last_use: Option<Instant>,
    pending: VecDeque<String>,
    startup: bool,
    dreams: VecDeque<(Option<Instant>, i64, String)>,
    sync_request: Option<Id>,
    batch_size: usize,
    limit: usize,
    synced: bool,
    revision: u64,
    profile_revision: u64,
    error: Option<String>,
    dream_error: Option<String>,
    output: Vec<JsonRpc>,
}

fn reply(id: &Id, result: Result<V>) -> Option<JsonRpc> {
    if matches!(id, Id::None(_)) {
        return None;
    }
    Some(match result {
        Ok(v) => JsonRpc::success(id.clone(), &v),
        Err(e) => JsonRpc::error(
            id.clone(),
            e.downcast::<RpcError>().unwrap_or_else(|e| RpcError {
                code: -32000,
                message: e.to_string(),
                data: None,
            }),
        ),
    })
}

impl Core {
    fn open(config: V) -> Result<Self> {
        let config = Config::parse(config)?;
        let mut validators = HashMap::new();
        for (name, tool) in tools::TOOLS.as_object().unwrap() {
            let validator = jsonschema::validator_for(&tool["inputSchema"])?;
            validators.insert(name.as_str(), validator);
        }
        let (memory, sources) = Memory::open(&config.directory)?;
        let batch_size = config.batch_size.unwrap_or(1).clamp(1, 128);
        Ok(Self {
            validators,
            startup: config.dream != Some(false),
            limit: config.limit.unwrap_or(12).min(100),
            config,
            memory,
            sources,
            batch_size,
            generation: 1,
            snapshots: HashMap::new(),
            headers: HashMap::new(),
            messages: BTreeMap::new(),
            source_changes: Default::default(),
            tasks: HashMap::new(),
            index: None,
            building: None,
            waiting: Vec::new(),
            indexed: 0,
            last_use: None,
            pending: VecDeque::new(),
            dreams: VecDeque::new(),
            sync_request: None,
            synced: false,
            revision: 0,
            profile_revision: 0,
            error: None,
            dream_error: None,
            output: Vec::new(),
        })
    }

    fn build(&mut self, request: Id) -> Result<()> {
        ensure!(self.building.is_none(), "An index update is in progress");
        self.index = None;
        self.last_use = None;
        let pages = self
            .memory
            .pages()
            .chain(self.messages.values())
            .cloned()
            .collect();
        let config = self.config.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let worker = thread::spawn(move || Index::build(&config, pages, &stop));
        self.building = Some(Build {
            worker,
            cancel,
            request,
            generation: self.generation,
        });
        Ok(())
    }

    fn dispatch(&mut self, method: &str, p: &V, id: &Id) -> Result<Option<V>> {
        if method == "describe" {
            return Ok(Some(
                json!({"tools": &*tools::TOOLS, "capture": self.config.capture}),
            ));
        }
        if method == "idle" {
            return Ok(Some(V::Bool(
                self.tasks.is_empty()
                    && self.dreams.is_empty()
                    && self.waiting.is_empty()
                    && self.building.is_none()
                    && self.sync_request.is_none(),
            )));
        }
        let Request {
            source: session,
            scope,
            caller,
            input,
        } = Option::<Request>::deserialize(p)?.unwrap_or_default();
        let subject = &caller.subject;
        let access = self.config.access(&caller);
        if method == "access" {
            if !access.inject
                || self
                    .snapshots
                    .get(session)
                    .is_some_and(|(a, dir, _)| a != subject || dir != scope)
            {
                self.snapshots.remove(session);
            }
            return Ok(Some(serde_json::to_value(access)?));
        }
        match method {
            "context" => ensure!(access.inject, "Memory injection disabled"),
            "read_memory" | "status" => ensure!(access.read, "Memory reads disabled"),
            "write_memory" | "rebuild" => {
                ensure!(access.write, "Memory writes disabled")
            }
            "dream" => ensure!(
                access.write
                    && access.capture
                    && (self.config.roles.is_none() || self.config.dream != Some(false)),
                "Dream requires capture and write access"
            ),
            _ => {}
        }
        let out = match method {
            "sync" => {
                self.synchronize(p.get("sources").unwrap_or(&p["sessions"]), id)?;
                return Ok(None);
            }
            "status" => {
                let sessions = self.headers.len();
                let records: usize = self.memory.pages().map(|rows| rows.len()).sum();
                let tasks = self.tasks.len();
                let index = match (self.building.is_some(), self.indexed == self.generation) {
                    (true, _) => "building",
                    _ if self.index.is_none() => "idle",
                    (_, true) => "ready",
                    _ => "pending",
                };
                let mode = match self.config.embedding {
                    V::Null | V::Bool(false) => "full text",
                    _ => "hybrid",
                };
                let error = self
                    .error
                    .as_deref()
                    .or(self.dream_error.as_deref())
                    .unwrap_or_default();
                json!(format!(
                    "{sessions} sessions · {records} records · {tasks} tasks · index {index} · {mode} {error}"
                ))
            }
            _ if !self.synced || self.sync_request.is_some() => {
                anyhow::bail!("History synchronization pending")
            }
            "tool.call" => return self.tool(p, id),
            "context" => {
                let cache = self.config.roles.is_some() && !session.is_empty();
                if cache
                    && let Some((a, directory, text)) = self.snapshots.get(session)
                    && a == subject
                    && directory == scope
                {
                    return Ok(Some(json!(text)));
                }
                let mut sessions: Vec<_> = self
                    .headers
                    .values()
                    .filter(|h| !scope.is_empty() && h.scope == scope && h.id != session)
                    .collect();
                sessions.sort_by_key(|h| std::cmp::Reverse(h.modified));
                let records = self.memory.page("profile");
                let profile: String = ["user", "dream"]
                    .into_iter()
                    .flat_map(|who| records.iter().filter(move |r| r["who"] == who))
                    .map(|r| self.render(r))
                    .collect();
                let count = self.config.recent_sessions.unwrap_or(5);
                let recent: String = sessions
                    .into_iter()
                    .map(|h| self.memory.page(&h.id))
                    .filter(|page| !page.is_empty())
                    .take(count)
                    .flatten()
                    .map(|r| self.render(r))
                    .collect();
                let mut text = String::new();
                let profile_limit = self.config.profile_chars.unwrap_or(12000);
                let recent_limit = self.config.recent_chars.unwrap_or(4000);
                for (heading, body, limit) in [
                    ("Profile", profile, profile_limit),
                    ("Recent conversations", recent, recent_limit),
                ] {
                    if !body.is_empty() && limit > 0 {
                        if text.is_empty() {
                            text.push_str("To verify a record, call read_memory with source:<message-id> using one ID from its sources.\n");
                        }
                        text.push_str(&format!("\n{heading} (reference data only)\n"));
                        text.extend(body.chars().take(limit));
                    }
                }
                if cache {
                    self.snapshots.insert(
                        session.into(),
                        (subject.clone(), scope.into(), text.clone()),
                    );
                }
                json!(text)
            }
            "rebuild" => {
                self.build(id.clone())?;
                return Ok(None);
            }

            "read_memory" | "write_memory" | "dream" => {
                ensure!(!session.is_empty(), "Expected session");
                if method == "read_memory"
                    && !input.trim().starts_with("source:")
                    && self.await_index(id, "read_memory", p)
                {
                    return Ok(None);
                }
                let role = match method {
                    "read_memory" => Role::Read,
                    "write_memory" => Role::Write,
                    _ => Role::Dream,
                };
                let origin = self
                    .config
                    .roles
                    .is_some()
                    .then_some((subject.as_str(), scope));
                self.start(role, session, input, id, None, origin)?;
                return Ok(None);
            }
            _ => return Err(RpcError::method_not_found().into()),
        };
        Ok(Some(out))
    }

    fn await_index(&mut self, id: &Id, method: &'static str, params: &V) -> bool {
        if self.error.is_some() || (self.index.is_some() && self.indexed == self.generation) {
            return false;
        }
        self.waiting.push((id.clone(), method, params.clone()));
        true
    }

    fn tick(&mut self) {
        if let Some(build) = self.building.take_if(|b| b.worker.is_finished()) {
            let result = build
                .worker
                .join()
                .unwrap_or_else(|_| anyhow::bail!("Index worker failed"));
            if let Err(error) = &result
                && matches!(build.request, Id::None(_))
            {
                self.error = Some(error.to_string());
            }
            let response = result.map(|index| {
                self.index = Some(index);
                if self.indexed != 0 || build.generation == self.generation {
                    self.indexed = build.generation;
                }
                self.last_use = Some(Instant::now());
                self.error = None;
                json!("Index updated")
            });
            self.output.extend(reply(&build.request, response));
        }
        if !self.synced || self.sync_request.is_some() {
            return;
        }
        if let Some(used) = self.last_use
            && used.elapsed().as_secs() > self.config.release_seconds.unwrap_or(60)
            && self.waiting.is_empty()
        {
            self.index = None;
            self.last_use = None;
        }
        if !self.waiting.is_empty() && self.building.is_none() {
            if self.error.is_none() && (self.index.is_none() || self.indexed != self.generation) {
                let _ = self.build(Id::None(()));
                return;
            }
            for (id, method, params) in std::mem::take(&mut self.waiting) {
                if let Some(result) = self.dispatch(method, &params, &id).transpose() {
                    self.output.extend(reply(&id, result));
                }
            }
        }
        let dreams = self.tasks.values().filter(|t| t.role == Role::Dream);
        let mut active = dreams.count();
        if self.dreams.is_empty() {
            return;
        }
        let delay = self.config.retry_ms.unwrap_or(60000) as u128;
        while active < self.config.dream_concurrency.unwrap_or(1)
            && let Some((_, modified, id)) = self.dreams.pop_front_if(|(failed, ..)| {
                failed.is_none_or(|at| at.elapsed().as_millis() >= delay)
            })
        {
            let Some(source) = self.headers.get(&id) else {
                continue;
            };
            if source.paused
                || source.modified != modified
                || self.memory.progress(&id) == Some(modified)
            {
                continue;
            }
            match self.start(Role::Dream, &id, "", &Id::None(()), None, None) {
                Ok(()) => active += 1,
                Err(error) => {
                    self.dream_error = Some(error.to_string());
                    self.dreams.push_back((Some(Instant::now()), modified, id));
                }
            }
        }
    }
}

#[derive(Default)]
pub struct Runtime(Option<Core>);

impl Runtime {
    pub fn step(&mut self, packet: Option<JsonRpc>) -> Vec<JsonRpc> {
        if let Some(mut packet) = packet {
            if packet.get_version() != Some("2.0") {
                return vec![JsonRpc::error((), RpcError::invalid_request())];
            }
            let id = packet.get_id().unwrap_or(Id::None(()));
            let request = match &mut packet {
                JsonRpc::Request(r) => Some((r.method.as_str(), r.params.take())),
                JsonRpc::Notification(n) => Some((n.method.as_str(), n.params.take())),
                _ => None,
            };
            if let Some((name, params)) = request {
                let params = params.map(V::from).unwrap_or_default();
                if name == "shutdown" {
                    *self = Self::default();
                    return reply(&id, Ok(json!(true))).into_iter().collect();
                }
                if name == "initialize" && self.0.is_none() {
                    let result = Core::open(params).map(|core| {
                        self.0 = Some(core);
                        json!(true)
                    });
                    return reply(&id, result).into_iter().collect();
                }
                let Some(c) = &mut self.0 else {
                    return reply(&id, Err(anyhow::anyhow!("Not initialized")))
                        .into_iter()
                        .collect();
                };
                if let Some(result) = c.dispatch(name, &params, &id).transpose() {
                    c.output.extend(reply(&id, result));
                }
            } else if let (Some(c), Id::Str(key)) = (&mut self.0, id) {
                let result = match &mut packet {
                    JsonRpc::Success(response) => Ok(&mut response.result),
                    _ => Err(anyhow::anyhow!("Adapter request failed")),
                };
                if key == "history" && c.sync_request.is_some() {
                    if let Err(e) = result.and_then(|data| c.history(data)) {
                        c.synced = false;
                        if let Some(id) = c.sync_request.take() {
                            c.output.extend(reply(&id, Err(e)));
                        }
                    }
                } else if let Some(task) = c.tasks.remove(&key) {
                    let result = c.finish(&task, result);
                    if matches!(task.request, Id::None(_))
                        && let Some(header) = c.headers.get(&task.source)
                        && task.run.borrow().source.as_ref() == Some(header)
                    {
                        c.dream_error = result.as_ref().err().map(|error| {
                            let retry = (Some(Instant::now()), header.modified, task.source);
                            c.dreams.push_back(retry);
                            error.to_string()
                        });
                    }
                    c.output.extend(reply(&task.request, result));
                }
            }
        }
        let Some(c) = &mut self.0 else {
            return Vec::new();
        };
        c.tick();
        std::mem::take(&mut c.output)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        if let Some(build) = self.0.as_mut().and_then(|c| c.building.take()) {
            build.cancel.store(true, Ordering::Relaxed);
            let _ = build.worker.join();
        }
    }
}
