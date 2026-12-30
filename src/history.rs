use super::{Core, reply};
use anyhow::{Context, Result, bail, ensure};
use jsonrpc_lite::{Id, JsonRpc};
use serde::Deserialize;
use serde_json::{Value as V, json};
use std::collections::{HashMap, HashSet};

#[derive(Clone, PartialEq, Deserialize)]
pub(super) struct Source {
    pub id: String,
    pub modified: i64,
    #[serde(default)]
    pub title: String,
    #[serde(default, alias = "project")]
    pub scope: String,
    #[serde(default, alias = "busy")]
    pub paused: bool,
}

#[derive(Deserialize)]
struct Document {
    #[serde(flatten)]
    source: Source,
    entries: Vec<V>,
}

impl Core {
    pub(super) fn synchronize(&mut self, sources: &V, id: &Id) -> Result<()> {
        ensure!(self.sync_request.is_none(), "Sync already pending");
        let mut inputs = Vec::<Source>::deserialize(sources)?;

        let mut documents = HashMap::new();
        for file in &self.config.documents {
            let path = self.config.directory.join(file);
            let Document { source, entries } = serde_json::from_slice(&std::fs::read(path)?)?;
            documents.insert(source.id.clone(), entries);
            inputs.push(source);
        }
        let count = inputs.len();
        let next: HashMap<_, _> = inputs.into_iter().map(|h| (h.id.clone(), h)).collect();
        ensure!(next.len() == count, "Duplicate source id");
        ensure!(
            !next.contains_key("") && !next.contains_key("profile"),
            "Invalid source id"
        );
        let missing = self.sources.keys().filter(|s| !next.contains_key(*s));
        let gone: Vec<_> = missing.cloned().collect();
        if !gone.is_empty() {
            let removed = gone.iter().flat_map(|s| &self.sources[s]);
            self.memory.withdraw(&gone, removed)?;
            for key in gone {
                self.messages.remove(&key);
                self.sources.remove(&key);
                self.source_changes.insert(key);
            }
            self.indexed = 0;
            self.snapshots.clear();
            self.revision += 1;
            self.generation += 1;
        }
        self.pending.clear();
        for (key, h) in &next {
            if let Some(old) = self.headers.get(key) {
                if old.title != h.title || old.scope != h.scope {
                    self.snapshots.clear();
                }
                if self.synced && old.modified == h.modified && self.messages.contains_key(key) {
                    continue;
                }
            }
            if let Some(rows) = documents.remove(key) {
                self.capture(key.clone(), rows)?;
            } else {
                self.pending.push_back(key.clone());
            }
        }
        self.headers = next;
        self.sync_request = Some(id.clone());
        self.sync_next().inspect_err(|_| {
            self.synced = false;
            self.sync_request = None;
        })
    }

    fn sync_next(&mut self) -> Result<()> {
        if let Some(id) = self.pending.front() {
            let size = self.batch_size;
            let params = if size > 1 {
                json!({"ids":self.pending.iter().take(size).collect::<Vec<_>>()})
            } else {
                json!({"id":id})
            };
            let request =
                JsonRpc::request_with_params("history".to_owned(), "session.read", params);
            self.output.push(request);
        } else {
            if !self.source_changes.is_empty() {
                self.memory
                    .sync_sources(&self.sources, &self.source_changes)?;
                self.source_changes.clear();
            }
            if std::mem::take(&mut self.startup) {
                for h in self.headers.values() {
                    if !h.paused
                        && h.modified >= self.config.since
                        && self.memory.progress(&h.id) != Some(h.modified)
                        && !self.messages[&h.id].is_empty()
                    {
                        self.dreams.push_back((None, h.modified, h.id.clone()));
                    }
                }
                self.dreams.make_contiguous().sort_unstable();
            }
            self.synced = true;
            self.output
                .extend(reply(&self.sync_request.take().unwrap(), Ok(json!(true))));
        }
        Ok(())
    }

    pub(super) fn history(&mut self, packet: &mut V) -> Result<()> {
        let batches = if self.batch_size > 1 {
            packet
                .as_array_mut()
                .context("History batch failed")?
                .as_mut_slice()
        } else {
            std::slice::from_mut(packet)
        };
        ensure!(
            batches.len() == self.batch_size.min(self.pending.len()),
            "Unexpected history batch size"
        );
        for batch in batches {
            let id = self.pending.pop_front().context("No outstanding session")?;
            let V::Array(rows) = batch.take() else {
                bail!("History read failed")
            };
            self.capture(id, rows)?;
        }
        self.sync_next()
    }

    fn capture(&mut self, id: String, mut rows: Vec<V>) -> Result<()> {
        let mut sources = Vec::with_capacity(rows.len());
        for row in &mut rows {
            let time = row["time"].as_i64().context("Invalid history time")?;
            ensure!(row["content"].is_string(), "Invalid history content");
            if self.config.roles.is_some() {
                let subject = row
                    .get("subject")
                    .unwrap_or(&row["agent"])
                    .as_str()
                    .unwrap_or_default();
                let capture = &self.config.capture;
                let &(from, until) = capture
                    .get(subject)
                    .or_else(|| capture.get("*"))
                    .context("Capture disabled")?;
                ensure!(
                    (from..=until.unwrap_or(i64::MAX)).contains(&time),
                    "History outside capture window"
                );
            }
            let key = row["id"].as_str().context("Missing source")?;
            sources.push(key.to_owned());
            row["sources"] = json!([key]);
            row["sessionID"] = json!(id);
        }
        if let Some(old) = self.sources.get(&id)
            && !sources.starts_with(old)
        {
            let keep: HashSet<_> = sources.iter().collect();
            let mut removed = old.iter().filter(|s| !keep.contains(s)).peekable();
            if removed.peek().is_some() {
                self.memory.withdraw(&[], removed)?;
                self.revision += 1;
                self.indexed = 0;
                self.snapshots.clear();
            }
        }
        rows.retain(|row| !self.memory.forgotten(row["id"].as_str().unwrap()));
        if self.messages.get(&id).is_some_and(|old| **old == rows)
            && self.sources.get(&id) == Some(&sources)
        {
            return Ok(());
        }
        self.messages.insert(id.clone(), rows.into());
        if self.sources.get(&id) != Some(&sources) {
            self.source_changes.insert(id.clone());
            self.sources.insert(id, sources);
        }
        self.generation += 1;
        Ok(())
    }
}
