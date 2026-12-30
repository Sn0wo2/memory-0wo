use anyhow::{Result, ensure};
use redb::{
    Database, DatabaseError, ReadableDatabase, ReadableTable, StorageError, TableDefinition,
    TableError,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::ErrorKind,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

type Key = [u8; 32];
type Spans = Vec<(usize, usize, String)>;
const BLOCKS: TableDefinition<(u8, u32), &[u8]> = TableDefinition::new("blocks");
const VALUE_BYTES: usize = 64 * 1024 - 64;

#[derive(Default, Deserialize, Serialize)]
struct Block {
    parts: Vec<(Key, Spans)>,
    keys: Vec<Key>,
    bytes: [Vec<u8>; size_of::<f32>()],
}

#[derive(Default)]
pub(super) struct Cache {
    pub dimension: usize,
    pub vectors: HashMap<Key, Arc<[f32]>>,
    pub parts: HashMap<Key, Spans>,
}

impl Cache {
    pub fn open(root: &Path, cancel: &AtomicBool) -> Result<(Database, Self)> {
        fs::create_dir_all(root)?;
        let path = root.join("vectors.redb");
        let db = match Database::builder()
            .set_cache_size(8 << 20)
            .set_check_integrity_on_open(true)
            .create(&path)
        {
            Ok(db) => db,
            Err(err) => {
                match err {
                    DatabaseError::Storage(StorageError::Corrupted(_))
                    | DatabaseError::UpgradeRequired(_) => {}
                    DatabaseError::Storage(StorageError::Io(ref e))
                        if matches!(
                            e.kind(),
                            ErrorKind::InvalidData | ErrorKind::UnexpectedEof
                        ) => {}
                    _ => return Err(err.into()),
                }
                fs::remove_file(&path)?;
                Database::create(&path)?
            }
        };
        let mut cache = Self::default();
        let tx = db.begin_read()?;
        let table = match tx.open_table(BLOCKS) {
            Ok(table) => table,
            Err(TableError::TableDoesNotExist(_)) => return Ok((db, cache)),
            Err(err) => return Err(err.into()),
        };
        let mut compressed = Vec::new();
        for id in 0..=u8::MAX {
            ensure!(!cancel.load(Ordering::Relaxed), "Index update cancelled");
            compressed.clear();
            for entry in table.range((id, 0)..=(id, u32::MAX))? {
                compressed.extend_from_slice(entry?.1.value());
            }
            if compressed.is_empty() {
                continue;
            }
            let block: Block = postcard::from_bytes(&zstd::decode_all(compressed.as_slice())?)?;
            cache.parts.extend(block.parts);
            if block.keys.is_empty() {
                continue;
            }
            let n = block.bytes[0].len() / block.keys.len();
            ensure!(
                n > 0
                    && (cache.dimension == 0 || cache.dimension == n)
                    && block
                        .bytes
                        .iter()
                        .all(|plane| plane.len() == n * block.keys.len()),
                "Invalid vector block"
            );
            cache.dimension = n;
            for (i, key) in block.keys.into_iter().enumerate() {
                let vector = (i * n..(i + 1) * n)
                    .map(|j| f32::from_le_bytes(block.bytes.each_ref().map(|plane| plane[j])))
                    .collect();
                cache.vectors.insert(key, vector);
            }
        }
        Ok((db, cache))
    }

    pub fn persist(self, mut db: Database, dirty: HashSet<u8>, cancel: &AtomicBool) -> Result<()> {
        if dirty.is_empty() {
            return Ok(());
        }
        let mut blocks: HashMap<u8, Block> =
            dirty.into_iter().map(|id| (id, Block::default())).collect();
        for (key, spans) in self.parts {
            if let Some(block) = blocks.get_mut(&key[0]) {
                block.parts.push((key, spans));
            }
        }
        for (key, vector) in self.vectors {
            if let Some(block) = blocks.get_mut(&key[0]) {
                block.keys.push(key);
                for value in vector.iter() {
                    for (plane, byte) in block.bytes.iter_mut().zip(value.to_le_bytes()) {
                        plane.push(byte);
                    }
                }
            }
        }
        let tx = db.begin_write()?;
        let mut table = tx.open_table(BLOCKS)?;
        for (id, block) in blocks {
            ensure!(!cancel.load(Ordering::Relaxed), "Index update cancelled");
            table.retain_in((id, 0)..=(id, u32::MAX), |_, _| false)?;
            if block.keys.is_empty() && block.parts.is_empty() {
                continue;
            }
            let bytes = zstd::bulk::compress(&postcard::to_stdvec(&block)?, 3)?;
            for (i, data) in bytes.chunks(VALUE_BYTES).enumerate() {
                table.insert((id, u32::try_from(i)?), data)?;
            }
        }
        drop(table);
        ensure!(!cancel.load(Ordering::Relaxed), "Index update cancelled");
        tx.commit()?;
        db.compact(Default::default())?;
        Ok(())
    }
}
