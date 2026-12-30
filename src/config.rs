use anyhow::{Context, Result, ensure};
use chrono::{DateTime, NaiveDate};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Clone, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Rule {
    capture: bool,
    read: bool,
    write: bool,
    capture_from: Value,
}

#[derive(Clone, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Config {
    pub directory: PathBuf,
    pub cache_directory: Option<PathBuf>,
    pub base_directory: PathBuf,
    pub documents: Vec<PathBuf>,
    #[serde(alias = "agents")]
    pub roles: Option<BTreeMap<String, Rule>>,
    capture_history_before: Value,
    #[serde(skip)]
    pub capture: BTreeMap<String, (i64, Option<i64>)>,
    auto: Option<bool>,
    pub dream: Option<bool>,
    pub dream_concurrency: Option<usize>,
    pub dream_chars: Option<usize>,
    pub history_prefix: bool,
    dream_from: Value,
    dream_retry_seconds: Option<f64>,
    pub task_timeout_seconds: Option<u32>,
    pub since: i64,
    pub retry_ms: Option<i64>,
    pub batch_size: Option<usize>,
    pub recent_sessions: Option<usize>,
    pub profile_chars: Option<usize>,
    pub recent_chars: Option<usize>,
    pub max_calls: Option<u64>,
    pub release_seconds: Option<u64>,
    pub limit: Option<usize>,
    pub half_life_days: Option<f64>,
    pub embedding: Value,
    pub reranker: Value,
    pub rerank_candidates: Option<usize>,
    pub rrf_k: Option<u32>,
    pub diversity: Option<f32>,
    pub semantic_weight: Option<f32>,
    pub assistant_weight: Option<f32>,
    pub decay_floor: Option<f32>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Caller {
    #[serde(alias = "agent")]
    pub subject: String,
    #[serde(alias = "temporary")]
    transient: bool,
    #[serde(alias = "excluded")]
    disabled: bool,
    read: Option<bool>,
    write: Option<bool>,
    capture: Option<bool>,
}

#[derive(Serialize)]
pub struct Access {
    pub read: bool,
    pub write: bool,
    pub capture: bool,
    pub inject: bool,
    available: Vec<&'static str>,
}

impl Config {
    pub fn parse(value: Value) -> Result<Self> {
        let legacy = value["agents"].is_object();
        let mut c: Self = serde_json::from_value(value)?;
        if legacy {
            c.task_timeout_seconds.get_or_insert(240);
        }
        ensure!(!c.directory.as_os_str().is_empty(), "Missing directory");
        c.directory = c.base_directory.join(c.directory);
        if let Some(path) = &mut c.cache_directory {
            ensure!(!path.as_os_str().is_empty(), "Missing cache directory");
            *path = c.base_directory.join(&*path);
        }
        let timestamp = |value: &Value| -> Result<i64> {
            if value.is_null() {
                return Ok(0);
            }
            if let Some(ms) = value.as_i64() {
                return Ok(ms);
            }
            let s = value
                .as_str()
                .context("Expected a date or epoch milliseconds")?;
            if let Ok(date) = s.parse::<NaiveDate>() {
                return Ok(date
                    .and_time(chrono::NaiveTime::MIN)
                    .and_utc()
                    .timestamp_millis());
            }
            Ok(DateTime::parse_from_rfc3339(s)
                .context("Expected an ISO timestamp")?
                .timestamp_millis())
        };
        if !c.dream_from.is_null() {
            c.since = timestamp(&c.dream_from)?;
        }
        if let Some(seconds) = c.dream_retry_seconds {
            c.retry_ms = Some((seconds * 1000.).round() as i64);
        }
        ensure!(c.retry_ms.is_none_or(|n| n > 0), "Invalid dream timing");
        let limits = [c.dream_concurrency, c.dream_chars, c.limit];
        ensure!(
            c.task_timeout_seconds != Some(0)
                && c.max_calls != Some(0)
                && !limits.contains(&Some(0)),
            "Invalid task limits"
        );
        ensure!(c.rrf_k != Some(0), "Invalid RRF constant");
        ensure!(
            c.rerank_candidates.is_none_or(|n| (1..=256).contains(&n)),
            "Invalid rerank candidates"
        );
        ensure!(c.half_life_days.is_none_or(|n| n > 0.), "Invalid half life");
        for weight in [
            c.semantic_weight,
            c.assistant_weight,
            c.diversity,
            c.decay_floor,
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                (0.0..=1.0).contains(&weight),
                "Weights must be between zero and one"
            );
        }
        if let Some(roles) = &c.roles {
            if !c.capture_history_before.is_null() {
                let until = timestamp(&c.capture_history_before)?;
                c.capture.insert("*".into(), (0, Some(until)));
            }
            for (name, rule) in roles {
                ensure!(!name.is_empty() && name != "*", "Invalid role");
                if !rule.capture {
                    continue;
                }
                let from = timestamp(&rule.capture_from)?;
                ensure!(from >= 0, "Invalid capture start");
                c.capture.insert(name.clone(), (from, None));
            }
        }
        Ok(c)
    }

    pub fn access(&self, caller: &Caller) -> Access {
        let rule = self
            .roles
            .as_ref()
            .and_then(|roles| roles.get(&caller.subject));
        let trusted = self.roles.is_none();
        let persistent = !caller.transient;
        let mut available = Vec::new();
        let mut enabled = |name: &'static str, allowed: bool, flag: Option<bool>| {
            if !allowed || caller.disabled {
                return false;
            }
            available.push(name);
            flag != Some(false)
        };
        let read = enabled("read", trusted || rule.is_some_and(|r| r.read), caller.read);
        let can_write = persistent && (trusted || rule.is_some_and(|r| r.write));
        let can_capture = persistent && (trusted || rule.is_some_and(|r| r.capture));
        Access {
            read,
            write: enabled("write", can_write, caller.write),
            capture: enabled("capture", can_capture, caller.capture),
            inject: read && persistent && self.auto != Some(false),
            available,
        }
    }
}
