use anyhow::{Context, Result, bail, ensure};
use fastembed::{
    InitOptionsUserDefined, Pooling, RerankInitOptionsUserDefined, TextEmbedding, TextRerank,
    TokenizerFiles, UserDefinedEmbeddingModel, UserDefinedRerankingModel,
};
use model2vec_rs::model::StaticModel;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
use sysinfo::System;

#[derive(Clone, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub(super) struct Model {
    #[serde(rename = "path")]
    weights: PathBuf,
    #[serde(skip)]
    resources: PathBuf,
    query_prefix: String,
    document_prefix: String,
    pooling: String,
    max_length: Option<usize>,
    intra_threads: usize,
    workers: usize,
}

pub(super) enum Encoder {
    Onnx(Box<TextEmbedding>),
    Static(Box<StaticModel>),
}

pub(super) struct Embedding {
    config: Model,
    pub fingerprint: [u8; 32],
    pub encoder: Option<Encoder>,
}

impl Model {
    pub fn parse(base: &Path, value: &Value, reranker: bool) -> Result<Option<Self>> {
        let mut model = match value {
            Value::Null | Value::Bool(false) => return Ok(None),
            Value::String(path) => Self {
                weights: path.into(),
                ..Self::default()
            },
            Value::Object(_) => Self::deserialize(value)?,
            _ => bail!("Expected a local model path, configuration or false"),
        };
        ensure!(!model.weights.as_os_str().is_empty(), "Empty model path");
        ensure!(model.max_length.is_none_or(|n| n > 2), "Invalid maxLength");
        let cpus = std::thread::available_parallelism().map_or(1, usize::from);
        if model.intra_threads == 0 {
            model.intra_threads =
                cpus.div_ceil(System::physical_core_count().unwrap_or(cpus).max(1));
        }
        if model.workers == 0 {
            model.workers = (cpus / model.intra_threads).max(1);
        }
        let path = base.join(&model.weights);
        if reranker && path.is_dir() {
            model.weights = ["model.onnx", "onnx/model.onnx"]
                .into_iter()
                .map(|n| path.join(n))
                .find(|p| p.is_file())
                .with_context(|| format!("Missing reranker weights in {}", path.display()))?;
            model.resources = path;
        } else {
            ensure!(
                path.is_file(),
                "Expected a weights file at {}",
                path.display()
            );
            let ext = path.extension().and_then(|s| s.to_str());
            let supported = ext == Some("onnx") || (!reranker && ext == Some("safetensors"));
            ensure!(
                supported,
                "Unsupported model weights file: {}",
                path.display()
            );
            let mut dir = path.parent().context("Missing model directory")?.to_owned();
            if reranker && dir.ends_with("onnx") && !dir.join("tokenizer.json").is_file() {
                dir.pop();
            }
            model.resources = dir;
            model.weights = path;
        }
        Ok(Some(model))
    }

    fn onnx(&self) -> Result<TokenizerFiles> {
        let read = |name: &str, optional: bool| {
            let path = self.resources.join(name);
            match fs::read(&path) {
                Err(e) if optional && e.kind() == std::io::ErrorKind::NotFound => {
                    Ok(b"{}".to_vec())
                }
                file => file.with_context(|| format!("Cannot read {}", path.display())),
            }
        };
        Ok(TokenizerFiles {
            tokenizer_file: read("tokenizer.json", false)?,
            tokenizer_config_file: read("tokenizer_config.json", false)?,
            config_file: read("config.json", true)?,
            special_tokens_map_file: read("special_tokens_map.json", true)?,
        })
    }

    pub fn reranker(&self) -> Result<TextRerank> {
        Ok(TextRerank::try_new_from_user_defined(
            UserDefinedRerankingModel::new(self.weights.clone(), self.onnx()?),
            RerankInitOptionsUserDefined::new()
                .with_max_length(self.max_length.unwrap_or(256))
                .with_intra_threads(self.intra_threads),
        )?)
    }

    pub fn capacity(&self) -> usize {
        (self.max_length.unwrap_or(512) - 2).min(480)
    }

    fn load(&self) -> Result<([u8; 32], Encoder)> {
        let mut hash = Sha256::new();
        let bytes = fs::read(&self.weights)?;
        let model = if self.weights.extension() == Some("safetensors".as_ref()) {
            let tokens = fs::read(self.resources.join("tokenizer.json"))?;
            let config = fs::read(self.resources.join("config.json"))?;
            hash.update(&bytes);
            hash.update(&tokens);
            hash.update(&config);
            hash.update(&self.document_prefix);
            let model = StaticModel::from_bytes(tokens, bytes, config, None)?;
            Encoder::Static(Box::new(model))
        } else {
            let files = self.onnx()?;
            let pooling = match self.pooling.to_ascii_lowercase().as_str() {
                "" | "cls" => Pooling::Cls,
                "mean" => Pooling::Mean,
                _ => bail!("Expected cls or mean pooling"),
            };
            let length = self.max_length.unwrap_or(512);
            hash.update(serde_json::to_vec(&(
                "fastembed-8.1.2",
                pooling == Pooling::Mean,
                length,
                &self.document_prefix,
            ))?);
            for file in [
                &bytes,
                &files.tokenizer_file,
                &files.tokenizer_config_file,
                &files.config_file,
                &files.special_tokens_map_file,
            ] {
                hash.update((file.len() as u64).to_le_bytes());
                hash.update(file);
            }
            Encoder::Onnx(Box::new(TextEmbedding::try_new_from_user_defined(
                UserDefinedEmbeddingModel::new(bytes, files).with_pooling(pooling),
                InitOptionsUserDefined::new()
                    .with_max_length(length)
                    .with_intra_threads(self.intra_threads),
            )?))
        };
        Ok((hash.finalize().into(), model))
    }
}

impl Embedding {
    pub fn open(config: Model) -> Result<Self> {
        let (fingerprint, encoder) = config.load()?;
        Ok(Self {
            config,
            fingerprint,
            encoder: Some(encoder),
        })
    }

    pub fn extra_workers(&self, count: usize) -> Result<Vec<Self>> {
        if self.config.workers == 1
            || count <= self.config.workers
            || !matches!(self.encoder, Some(Encoder::Onnx(_)))
        {
            return Ok(Vec::new());
        }
        let Ok(mut system) = System::new() else {
            return Ok(Vec::new());
        };
        system.refresh_memory();
        let bytes = self.config.weights.metadata()?.len().max(1);
        let workers = self
            .config
            .workers
            .min(count.isqrt())
            .min((system.available_memory() / bytes).isqrt() as usize);
        Ok((1..workers)
            .map(|_| Self {
                config: self.config.clone(),
                fingerprint: self.fingerprint,
                encoder: None,
            })
            .collect())
    }

    pub fn embed(&mut self, text: &str, query: bool) -> Result<Vec<f32>> {
        if self.encoder.is_none() {
            let (fingerprint, model) = self.config.load()?;
            ensure!(
                fingerprint == self.fingerprint,
                "Model changed. Rebuild the index."
            );
            self.encoder = Some(model);
        }
        let config = &self.config;
        let prefix = if query {
            &config.query_prefix
        } else {
            &config.document_prefix
        };
        let prefixed = (!prefix.is_empty()).then(|| format!("{prefix}{text}"));
        let input = prefixed.as_deref().unwrap_or(text);
        let vector = match self.encoder.as_mut().unwrap() {
            Encoder::Static(model) => model.encode_single(input),
            Encoder::Onnx(model) => model
                .embed([input], Some(1))?
                .pop()
                .context("Missing embedding")?,
        };
        ensure!(
            !vector.is_empty() && vector.iter().all(|v| v.is_finite()),
            "Invalid embedding"
        );
        Ok(vector)
    }
}
