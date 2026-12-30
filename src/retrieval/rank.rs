use super::{BM25_K1, Index, terms};
use anyhow::{Context, Result, ensure};
use rankops::{MmrConfig, WeightedConfig, mmr, rrf_weighted, weighted, weighted_multi};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use vecstore::simd::cosine_similarity_simd;

impl Index {
    pub fn search(
        &mut self,
        args: &Value,
        limit: usize,
        half_life_days: f64,
    ) -> Result<Vec<Value>> {
        let query = args["query"].as_str().context("Missing query")?.trim();
        if query.is_empty() || limit == 0 || self.chunks.is_empty() {
            return Ok(Vec::new());
        }
        let chunks = &self.chunks;
        let pages = &self.pages;
        let row = |i: usize| &pages[chunks[i].page][chunks[i].row];
        let dates =
            args["from"].as_i64().unwrap_or(i64::MIN)..=args["to"].as_i64().unwrap_or(i64::MAX);
        let alpha = self.semantic_weight;
        let mut semantic = Vec::new();
        if let Some(model) = self.embedding.as_mut().filter(|_| alpha > 0.) {
            let vector = model.embed(query, true)?;
            ensure!(
                vector.len() == chunks[0].vector.len(),
                "Query embedding dimension mismatch"
            );
            for (i, chunk) in chunks
                .iter()
                .enumerate()
                .filter(|(_, c)| dates.contains(&c.time))
            {
                let score = cosine_similarity_simd(&vector, &chunk.vector);
                if score.is_finite() && score > 0. {
                    semantic.push((i, score));
                }
            }
        }
        let mut lexical = Vec::new();
        if alpha < 1. || semantic.is_empty() {
            let mut scores = HashMap::new();
            for term in terms(query) {
                let Some(list) = self.postings.get(&term) else {
                    continue;
                };
                let df = list.len() as f32;
                let idf = ((chunks.len() as f32 - df + 0.5) / (df + 0.5)).ln();
                for &(i, tf) in list {
                    let i = i as usize;
                    if dates.contains(&chunks[i].time) {
                        let tf = tf as f32;
                        let numerator = tf * (BM25_K1 + 1.0);
                        *scores.entry(i).or_insert(0.0) +=
                            idf * (numerator / (tf + self.bm25_norm[i]));
                    }
                }
            }
            lexical.extend(scores);
        }
        let depth = (limit * 8).max(256);
        let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        for list in [&mut semantic, &mut lexical] {
            if list.len() > depth {
                list.select_nth_unstable_by(depth, order);
                list.truncate(depth);
            }
            list.sort_unstable_by(order);
        }
        let mut ranked = if semantic.is_empty() {
            for (_, score) in &mut lexical {
                *score = 1. + score.max(0.);
            }
            lexical
        } else if lexical.is_empty() {
            semantic
        } else {
            let ranks = rrf_weighted(&[&semantic, &lexical], &[alpha, 1. - alpha], self.rrf)?;
            weighted_multi(
                &[(&ranks, 1.), (&semantic, alpha), (&lexical, 1. - alpha)],
                true,
                None,
            )?
        };
        let now = chrono::Utc::now().timestamp_millis();
        let decay = args["historical"] != true && half_life_days > 0.;
        for (i, score) in &mut ranked {
            let chunk = &chunks[*i];
            if row(*i)["role"] == "assistant" {
                *score *= self.assistant_weight;
            }
            if decay {
                let age = now.saturating_sub(chunk.time).max(0) as f64 / 86_400_000.;
                *score *= self.decay_floor
                    + (1. - self.decay_floor) * (-age / half_life_days).exp2() as f32;
            }
        }
        ranked.sort_unstable_by(order);
        let mut seen = HashSet::new();
        let mut texts = HashSet::new();
        ranked.retain(|(i, _)| {
            let row = row(*i);
            let Some(ids) = row["sources"].as_array() else {
                return true;
            };
            if ids.iter().all(|id| seen.contains(id))
                || (row["role"] == "assistant" && !texts.insert(chunks[*i].content(pages)))
            {
                return false;
            }
            seen.extend(ids);
            true
        });
        if ranked.len() > 1
            && let Some(config) = &self.reranker
        {
            ranked.truncate(self.rerank_candidates.max(limit));
            if self.cross_encoder.is_none() {
                self.cross_encoder = Some(config.reranker()?);
            }
            let documents: Vec<_> = ranked
                .iter()
                .map(|(i, _)| chunks[*i].content(pages))
                .collect();
            let results =
                self.cross_encoder
                    .as_mut()
                    .unwrap()
                    .rerank(query, documents, false, Some(8))?;
            let scores: Vec<_> = results
                .into_iter()
                .map(|hit| (ranked[hit.index].0, hit.score))
                .collect();
            ranked = weighted(&ranked, &scores, WeightedConfig::new(0.3, 0.7));
            ranked.sort_unstable_by(order);
        }
        if self.diversity > 0. && self.embedding.is_some() && ranked.len() > limit {
            ranked = mmr(
                &ranked,
                |&a, &b| cosine_similarity_simd(&chunks[a].vector, &chunks[b].vector),
                MmrConfig {
                    lambda: 1. - self.diversity,
                    top_k: limit,
                },
            );
        }
        Ok(ranked
            .into_iter()
            .take(limit)
            .map(|(i, _)| {
                let mut result = serde_json::Map::new();
                for (key, value) in row(i).as_object().unwrap() {
                    let value = if key == "content" {
                        chunks[i].content(pages).into()
                    } else {
                        value.clone()
                    };
                    result.insert(key.clone(), value);
                }
                Value::Object(result)
            })
            .collect())
    }
}
