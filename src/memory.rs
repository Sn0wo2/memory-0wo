use crate::history::Source;
use anyhow::{Context, Result, ensure};
use chrono::DateTime;
use redb::{Database, ReadableTable, TableDefinition};
use sanitize_filename::{Options, sanitize_with_options};
use serde_json::Value;
use serde_jsonlines::{WriteExt, json_lines};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};
use tempfile::NamedTempFile;

#[derive(Clone, Default)]
struct Page {
    file: PathBuf,
    rows: Arc<Vec<Value>>,
}

#[derive(Default)]
pub(super) struct Edits {
    pub profile: Option<Vec<Value>>,
    pub summary: Option<Vec<Value>>,
    pub forgotten: BTreeSet<String>,
    pub replaced: bool,
}

pub(super) type Sources = HashMap<String, Vec<String>>;
const SOURCES: TableDefinition<&str, &[u8]> = TableDefinition::new("sources");
const STATE: TableDefinition<&str, &[u8]> = TableDefinition::new("state");

pub struct Memory {
    database: Database,
    root: PathBuf,
    pages: BTreeMap<String, Page>,
    progress: BTreeMap<String, i64>,
    forgotten: BTreeSet<String>,
}

impl Memory {
    pub fn open(root: &Path) -> Result<(Self, Sources)> {
        fs::create_dir_all(root.join("summary"))?;
        let journal = root.join(".rollback");
        if journal.try_exists()? {
            Self::apply(root, serde_json::from_slice(&fs::read(&journal)?)?)?;
            fs::remove_file(journal)?;
        }
        let path = root.join("memory.redb");
        let mut options = Database::builder();
        options.set_check_integrity_on_open(true);
        let database = if path.try_exists()? {
            options.open(path)?
        } else {
            options.create(path)?
        };
        let tx = database.begin_write()?;
        let mut meta = tx.open_table(STATE)?;
        let mut table = tx.open_table(SOURCES)?;
        if let Some(undo) = meta.remove("undo")? {
            Self::apply(root, serde_json::from_slice(undo.value())?)?;
        }
        if meta.get("progress")?.is_none() {
            for (key, name, empty) in [
                ("progress", "state.json", "{}"),
                ("forgotten", "forgotten.json", "[]"),
            ] {
                let path = root.join(name);
                let data = if path.try_exists()? {
                    fs::read(path)?
                } else {
                    empty.as_bytes().to_vec()
                };
                meta.insert(key, data.as_slice())?;
            }
            let path = root.join("sources.json");
            if path.try_exists()? {
                for (id, messages) in serde_json::from_slice::<Sources>(&fs::read(path)?)? {
                    table.insert(id.as_str(), postcard::to_stdvec(&messages)?.as_slice())?;
                }
            }
        }
        let progress =
            serde_json::from_slice(meta.get("progress")?.context("Missing progress")?.value())?;
        let forgotten = serde_json::from_slice(
            meta.get("forgotten")?
                .context("Missing exclusions")?
                .value(),
        )?;
        let mut sources = Sources::new();
        for entry in table.iter()? {
            let (id, data) = entry?;
            sources.insert(id.value().to_owned(), postcard::from_bytes(data.value())?);
        }
        drop(table);
        drop(meta);
        tx.commit()?;
        let mut memory = Self {
            database,
            root: root.into(),
            progress,
            forgotten,
            pages: BTreeMap::new(),
        };
        let profile = root.join("profile.jsonl");
        File::options().create(true).append(true).open(&profile)?;
        let mut files = vec![profile];
        for day in fs::read_dir(root.join("summary"))? {
            let day = day?;
            if !day.file_type()?.is_dir() {
                continue;
            }
            for entry in fs::read_dir(day.path())? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_file() && path.extension().is_some_and(|e| e == "jsonl") {
                    files.push(path);
                }
            }
        }
        for path in files {
            let file = path.strip_prefix(root)?;
            let rows = json_lines::<Value, _>(&path)?.collect::<std::io::Result<Vec<_>>>()?;
            let profile = file == Path::new("profile.jsonl");
            let id = if profile {
                "profile"
            } else {
                rows.first()
                    .and_then(|r| r["sessionID"].as_str())
                    .context("invalid summary")?
            };
            ensure!(
                profile == (id == "profile") && !memory.pages.contains_key(id),
                "inconsistent memory page"
            );
            for row in &rows {
                let sources = row["sources"]
                    .as_array()
                    .context("missing memory sources")?;
                ensure!(
                    row["sessionID"] == id
                        && row["id"].is_string()
                        && sources.iter().all(Value::is_string),
                    "invalid memory record"
                );
            }
            memory.pages.insert(
                id.to_owned(),
                Page {
                    file: file.into(),
                    rows: rows.into(),
                },
            );
        }
        Ok((memory, sources))
    }

    pub(super) fn sync_sources(&self, sources: &Sources, changes: &HashSet<String>) -> Result<()> {
        let tx = self.database.begin_write()?;
        let mut table = tx.open_table(SOURCES)?;
        for id in changes {
            if let Some(messages) = sources.get(id) {
                table.insert(id.as_str(), postcard::to_stdvec(messages)?.as_slice())?;
            } else {
                table.remove(id.as_str())?;
            }
        }
        drop(table);
        tx.commit()?;
        Ok(())
    }

    pub fn pages(&self) -> impl Iterator<Item = &Arc<Vec<Value>>> {
        self.pages.values().map(|p| &p.rows)
    }

    pub fn page(&self, id: &str) -> &[Value] {
        self.pages.get(id).map_or(&[], |page| page.rows.as_slice())
    }

    pub fn progress(&self, id: &str) -> Option<i64> {
        self.progress.get(id).copied()
    }

    pub fn forgotten(&self, id: &str) -> bool {
        self.forgotten.contains(id)
    }

    pub fn commit(&mut self, source: Option<&Source>, edits: Edits) -> Result<()> {
        let mut pages = BTreeMap::new();
        let mut progress = self.progress.clone();
        if let Some(rows) = edits.profile {
            pages.insert(
                "profile".to_string(),
                Page {
                    file: "profile.jsonl".into(),
                    rows: rows.into(),
                },
            );
        }
        if let Some(Source {
            id,
            modified,
            title,
            ..
        }) = source
        {
            progress.insert(id.clone(), *modified);
            let date =
                DateTime::from_timestamp_millis(*modified).context("invalid session time")?;
            let name: String = title.trim().chars().take(72).collect();
            let options = Options {
                windows: true,
                replacement: "_",
                ..Options::default()
            };
            let name = sanitize_with_options(name.trim_end_matches(['.', ' ']), options);
            let title = if name.is_empty() { "Untitled" } else { &name };
            let dir = PathBuf::from("summary").join(date.format("%Y-%m-%d").to_string());
            let old = self.pages.get(id);
            let mut file = dir.join(format!("{title}.jsonl"));
            let mut n = 1;
            while old.is_none_or(|p| p.file != file) && self.root.join(&file).try_exists()? {
                n += 1;
                file = dir.join(format!("{title} ({n}).jsonl"));
            }
            if let Some(rows) = edits
                .summary
                .map(Arc::new)
                .or_else(|| old.map(|p| p.rows.clone()))
            {
                pages.insert(id.clone(), Page { file, rows });
            }
        }
        if !edits.forgotten.is_empty() {
            let excluded = |s: &Value| s.as_str().is_some_and(|id| edits.forgotten.contains(id));
            for (id, old) in &self.pages {
                let page = pages.get(id).unwrap_or(old);
                let affected = |r: &Value| {
                    r["who"] == "dream" && r["sources"].as_array().unwrap().iter().any(excluded)
                };
                if !page.rows.iter().any(affected) {
                    continue;
                }
                let page = pages.entry(id.clone()).or_insert_with(|| old.clone());
                Arc::make_mut(&mut page.rows).retain_mut(|r| {
                    if r["who"] != "dream" {
                        return true;
                    }
                    let sources = r["sources"].as_array_mut().unwrap();
                    sources.retain(|s| !excluded(s));
                    !sources.is_empty()
                });
                progress.remove(id);
            }
        }
        self.publish(pages, progress, edits.forgotten)
    }

    pub fn withdraw<'a>(
        &mut self,
        ids: &'a [String],
        sources: impl Iterator<Item = &'a String>,
    ) -> Result<()> {
        let removed: HashSet<_> = ids.iter().chain(sources).map(String::as_str).collect();
        let mut pages = BTreeMap::new();
        let mut progress = self.progress.clone();
        for id in ids {
            if id == "profile" {
                continue;
            }
            progress.remove(id);
            if self.pages.contains_key(id) {
                pages.insert(id.clone(), Page::default());
            }
        }
        let affected = |r: &Value| {
            r["sources"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| removed.contains(s.as_str().unwrap()))
        };
        for (id, page) in &self.pages {
            if !pages.contains_key(id) && page.rows.iter().any(affected) {
                let mut page = page.clone();
                Arc::make_mut(&mut page.rows).retain(|r| !affected(r));
                pages.insert(id.clone(), page);
                progress.remove(id);
            }
        }
        self.publish(pages, progress, BTreeSet::new())
    }

    fn apply(root: &Path, files: BTreeMap<PathBuf, Option<String>>) -> Result<()> {
        for (file, data) in files {
            ensure!(
                file.components()
                    .all(|c| matches!(c, std::path::Component::Normal(_))),
                "invalid rollback path"
            );
            let path = root.join(file);
            if let Some(data) = data {
                let mut temp = NamedTempFile::new_in(root)?;
                temp.write_all(data.as_bytes())?;
                temp.as_file().sync_all()?;
                temp.persist(path)?;
            } else if path.try_exists()? {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    fn publish(
        &mut self,
        pages: BTreeMap<String, Page>,
        progress: BTreeMap<String, i64>,
        mut exclusions: BTreeSet<String>,
    ) -> Result<()> {
        let mut changes = BTreeMap::new();
        let removed = |id: &str, page: &Page| id != "profile" && page.rows.is_empty();
        for (id, page) in &pages {
            if let Some(old) = self.pages.get(id)
                && (page.file != old.file || removed(id, page))
            {
                changes.insert(old.file.clone(), None);
            }
            if !removed(id, page) {
                let mut data = Vec::new();
                data.write_json_lines(page.rows.iter())?;
                changes.insert(page.file.clone(), Some(String::from_utf8(data)?));
            }
        }
        if !exclusions.is_empty() {
            exclusions.extend(self.forgotten.iter().cloned());
        }
        if changes.is_empty() && self.progress == progress && exclusions.is_empty() {
            return Ok(());
        }
        let mut backups = BTreeMap::new();
        for file in changes.keys() {
            let path = self.root.join(file);
            fs::create_dir_all(path.parent().unwrap())?;
            let prior = path
                .try_exists()?
                .then(|| fs::read_to_string(path))
                .transpose()?;
            backups.insert(file.clone(), prior);
        }
        if !backups.is_empty() {
            let journal = self.database.begin_write()?;
            ensure!(
                journal
                    .open_table(STATE)?
                    .insert("undo", serde_json::to_vec(&backups)?.as_slice())?
                    .is_none(),
                "Pending recovery"
            );
            journal.commit()?;
        }
        let stored = (|| -> Result<()> {
            Self::apply(&self.root, changes)?;
            let tx = self.database.begin_write()?;
            let mut table = tx.open_table(STATE)?;
            if self.progress != progress {
                table.insert("progress", serde_json::to_vec(&progress)?.as_slice())?;
            }
            if !exclusions.is_empty() {
                table.insert("forgotten", serde_json::to_vec(&exclusions)?.as_slice())?;
            }
            table.remove("undo")?;
            drop(table);
            tx.commit()?;
            Ok(())
        })();
        if let Err(error) = stored {
            Self::apply(&self.root, backups).context(error.to_string())?;
            let tx = self.database.begin_write()?;
            tx.open_table(STATE)?.remove("undo")?;
            tx.commit()?;
            return Err(error);
        }
        for (id, page) in pages {
            if removed(&id, &page) {
                self.pages.remove(&id);
            } else {
                self.pages.insert(id, page);
            }
        }
        self.progress = progress;
        if !exclusions.is_empty() {
            self.forgotten = exclusions;
        }
        Ok(())
    }
}
