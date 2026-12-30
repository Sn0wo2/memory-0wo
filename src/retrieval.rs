use crate::config::Config;
mod cache;
mod model;
mod rank;

use anyhow::{Context, Result, ensure};
use cache::Cache;
use fastembed::TextRerank;
use jieba_rs::Jieba;
use model::{Embedding, Model};
use rankops::RrfConfig;
use rayon::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
    ops::Range,
    sync::{
        Arc, LazyLock,
        atomic::{AtomicBool, Ordering},
    },
};
use text_splitter::TextSplitter;

fn terms(text: &str) -> impl Iterator<Item = u64> {
    static JIEBA: LazyLock<Jieba> = LazyLock::new(Jieba::new);
    JIEBA
        .cut_for_search(text, true)
        .into_iter()
        .filter(|token| token.word.chars().any(char::is_alphanumeric))
        .map(|token| {
            let digest = Sha256::digest(token.word.to_lowercase());
            u64::from_le_bytes(digest[..8].try_into().unwrap())
        })
}

struct Chunk {
    page: usize,
    row: usize,
    span: Range<usize>,
    time: i64,
    vector: Arc<[f32]>,
}

impl Chunk {
    fn content<'a>(&self, pages: &'a [Arc<Vec<Value>>]) -> &'a str {
        &pages[self.page][self.row]["content"].as_str().unwrap()[self.span.clone()]
    }
}

const BM25_K1: f32 = 1.2;

pub struct Index {
    pages: Vec<Arc<Vec<Value>>>,
    postings: HashMap<u64, Vec<(u32, u32)>>,
    bm25_norm: Vec<f32>,
    chunks: Vec<Chunk>,
    embedding: Option<Embedding>,
    reranker: Option<Model>,
    cross_encoder: Option<TextRerank>,
    semantic_weight: f32,
    assistant_weight: f32,
    decay_floor: f32,
    rrf: RrfConfig,
    diversity: f32,
    rerank_candidates: usize,
}

impl Index {
    pub fn build(
        config: &Config,
        pages: Vec<Arc<Vec<Value>>>,
        cancel: &AtomicBool,
    ) -> Result<Self> {
        let root = config.cache_directory.as_ref().unwrap_or(&config.directory);
        let model = Model::parse(&config.base_directory, &config.embedding, false)?;
        let capacity = model.as_ref().map_or(480, Model::capacity);
        let mut embedding = model.map(Embedding::open).transpose()?;
        let reranker = Model::parse(&config.base_directory, &config.reranker, true)?;
        let cross_encoder = reranker.as_ref().map(Model::reranker).transpose()?;
        let (database, mut cached) = Cache::open(root, cancel)?;
        let mut postings = HashMap::<u64, Vec<(u32, u32)>>::new();
        let mut bm25_norm = Vec::new();
        let mut total_length = 0usize;
        let mut chunks = Vec::with_capacity(pages.iter().map(|page| page.len()).sum());
        let mut dirty = HashSet::new();
        let mut next = Cache::default();
        let mut pending = HashMap::new();
        let empty = Arc::<[f32]>::default();
        let splitter = TextSplitter::new(capacity);
        for (page, rows) in pages.iter().enumerate() {
            for (row, value) in rows.iter().enumerate() {
                ensure!(!cancel.load(Ordering::Relaxed), "Index update cancelled");
                let time = value["time"].as_i64().context("missing row time")?;
                let content = value["content"].as_str().context("missing row content")?;
                let digest: [u8; 32] = Sha256::new()
                    .chain_update(capacity.to_le_bytes())
                    .chain_update(content)
                    .finalize()
                    .into();
                let spans = next.parts.entry(digest).or_insert_with(|| {
                    cached
                        .parts
                        .remove(&digest)
                        .filter(|spans| {
                            spans.iter().all(|(start, end, _)| {
                                start < end && content.get(*start..*end).is_some()
                            })
                        })
                        .unwrap_or_else(|| {
                            dirty.insert(digest[0]);
                            splitter
                                .chunk_indices(content)
                                .map(|(start, part)| {
                                    let mut tokens = String::new();
                                    for id in terms(part) {
                                        write!(tokens, "{id:016x} ").unwrap();
                                    }
                                    (start, start + part.len(), tokens)
                                })
                                .collect()
                        })
                });
                for (start, end, tokens) in spans.iter() {
                    ensure!(!cancel.load(Ordering::Relaxed), "Index update cancelled");
                    let part = &content[*start..*end];
                    let vector = if let Some(model) = &embedding {
                        let key: [u8; 32] = Sha256::new()
                            .chain_update(model.fingerprint)
                            .chain_update(part)
                            .finalize()
                            .into();
                        if let Some(vector) = next.vectors.get(&key) {
                            vector.clone()
                        } else if let Some(vector) = cached.vectors.remove(&key).filter(|v| {
                            !v.is_empty()
                                && v.len() == cached.dimension
                                && v.iter().all(|x| x.is_finite())
                        }) {
                            next.dimension = vector.len();
                            next.vectors.insert(key, vector.clone());
                            vector
                        } else {
                            pending
                                .entry(key)
                                .or_insert_with(|| (Vec::new(), empty.clone()))
                                .0
                                .push(chunks.len());
                            empty.clone()
                        }
                    } else {
                        empty.clone()
                    };
                    let chunk = u32::try_from(chunks.len())?;
                    let mut length = 0usize;
                    for token in tokens.split_ascii_whitespace() {
                        let id = u64::from_str_radix(token, 16)?;
                        let list = postings.entry(id).or_default();
                        match list.last_mut() {
                            Some((i, tf)) if *i == chunk => *tf += 1,
                            _ => list.push((chunk, 1)),
                        }
                        length += 1;
                    }
                    total_length += length;
                    bm25_norm.push(length as f32);
                    chunks.push(Chunk {
                        page,
                        row,
                        span: *start..*end,
                        time,
                        vector,
                    });
                }
            }
        }
        dirty.extend(
            cached
                .parts
                .keys()
                .chain(cached.vectors.keys())
                .map(|key| key[0]),
        );
        drop(cached);
        if total_length > 0 {
            let avg_length = total_length as f32 / chunks.len() as f32;
            for length in &mut bm25_norm {
                *length = BM25_K1 * (1.0 - 0.75 + 0.75 * (*length / avg_length));
            }
        }
        if let Some(model) = embedding.as_mut().filter(|_| !pending.is_empty()) {
            dirty.extend(pending.keys().map(|key| key[0]));
            let mut workers = model.extra_workers(pending.len())?;
            let mut jobs: Vec<_> = pending.values_mut().collect();
            let size = jobs.len().div_ceil(workers.len() + 1);
            jobs.par_chunks_mut(size)
                .zip(rayon::iter::once(model).chain(workers.par_iter_mut()))
                .try_for_each(|(batch, worker)| -> Result<()> {
                    for (ids, vector) in batch.iter_mut().map(|job| &mut **job) {
                        ensure!(!cancel.load(Ordering::Relaxed), "Index update cancelled");
                        let part = chunks[ids[0]].content(&pages);
                        *vector = worker.embed(part, false)?.into();
                    }
                    Ok(())
                })?;
            for (key, (ids, vector)) in pending {
                ensure!(
                    next.dimension == 0 || next.dimension == vector.len(),
                    "inconsistent embedding dimensions"
                );
                next.dimension = vector.len();
                for id in ids {
                    chunks[id].vector = vector.clone();
                }
                next.vectors.insert(key, vector);
            }
        }
        ensure!(!cancel.load(Ordering::Relaxed), "Index update cancelled");
        next.persist(database, dirty, cancel)?;
        Ok(Self {
            pages,
            postings,
            bm25_norm,
            chunks,
            embedding,
            reranker,
            cross_encoder,
            semantic_weight: config.semantic_weight.unwrap_or(0.55),
            assistant_weight: config.assistant_weight.unwrap_or(0.65),
            decay_floor: config.decay_floor.unwrap_or(0.65),
            diversity: config.diversity.unwrap_or(0.1),
            rrf: RrfConfig::new(config.rrf_k.unwrap_or(8)),
            rerank_candidates: config.rerank_candidates.unwrap_or(16),
        })
    }
}
