// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::sync::{Arc, OnceLock};

use async_trait::async_trait;

use crate::cache::IcebergMetadataCache;
use crate::spec::{
    FieldSummary, Literal, Manifest, ManifestEntry, ManifestEntryRef, ManifestFile, ManifestList,
    ManifestListLoader, ManifestLoader, PrimitiveLiteral,
};
use crate::{Error, ErrorKind, Result};

pub(crate) const DEFAULT_CACHE_SIZE_BYTES: u64 = 128 * 1024 * 1024;
const ESTIMATED_SCHEMA_FIELD_BYTES: usize = 1536;

#[derive(Clone, Debug)]
pub(crate) enum CachedItem {
    ManifestList(Arc<ManifestList>),
    Manifest(Arc<Manifest>),
}

#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub(crate) enum CachedObjectKey {
    // Keyed by location alone. A location holds one set of immutable bytes, and
    // a cache is bound to one table, so the first access parses those bytes
    // under the table's then-current format version and every later access
    // shares that entry. The key omits the format version even if the version
    // upgrades across table snapshots.
    ManifestList(String),
    // Keyed by the path plus every manifest-list value that `ManifestReader`
    // inherits onto the parsed entries. The same physical manifest can be
    // referenced under different values: `first_row_id` differs across
    // snapshots and branches, and `sequence_number` differs when a transaction
    // retry reuses a manifest it wrote under an earlier attempt's manifest
    // list. A key missing any of these would serve one reference's inherited
    // values for another.
    Manifest(ManifestKey),
}

/// Identifies a parsed manifest: its path plus every manifest-list value the
/// reader inherits onto its entries. Two references to one physical manifest
/// with different inherited values parse to different entries, so anything
/// derived from parsed entries must be keyed by this, not by path alone.
#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct ManifestKey {
    path: String,
    added_snapshot_id: i64,
    sequence_number: i64,
    first_row_id: Option<u64>,
}

impl ManifestKey {
    pub(crate) fn new(manifest_file: &ManifestFile) -> Self {
        Self {
            path: manifest_file.manifest_path.clone(),
            added_snapshot_id: manifest_file.added_snapshot_id,
            sequence_number: manifest_file.sequence_number,
            first_row_id: manifest_file.first_row_id,
        }
    }

    /// Returns the location of the manifest file.
    pub fn path(&self) -> &str {
        &self.path
    }
}

/// An [`IcebergMetadataCache`] that keeps decoded manifests and manifest lists in memory.
///
/// Clones share their entries.
#[derive(Clone)]
pub struct InMemoryMetadataCache {
    cache: Arc<OnceLock<moka::future::Cache<CachedObjectKey, CachedItem>>>,
    capacity_bytes: u64,
}

// moka's `Debug` prints every entry, which would dump each cached manifest.
impl fmt::Debug for InMemoryMetadataCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemoryMetadataCache")
            .field("capacity_bytes", &self.capacity_bytes)
            .field(
                "entry_count",
                &self.cache.get().map(|cache| cache.entry_count()),
            )
            .finish()
    }
}

impl Default for InMemoryMetadataCache {
    fn default() -> Self {
        Self::new(DEFAULT_CACHE_SIZE_BYTES)
    }
}

impl InMemoryMetadataCache {
    /// Creates a cache holding up to about `capacity_bytes` of decoded metadata; `0` disables it.
    ///
    /// Metadata larger than the whole capacity is not cached.
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            cache: Arc::new(OnceLock::new()),
            capacity_bytes,
        }
    }

    fn cache(&self) -> Option<&moka::future::Cache<CachedObjectKey, CachedItem>> {
        if self.capacity_bytes == 0 {
            return None;
        }
        Some(self.cache.get_or_init(|| {
            moka::future::Cache::builder()
                .weigher(|key: &CachedObjectKey, item: &CachedItem| {
                    u32::try_from(key.memory_size() + item.memory_size()).unwrap_or(u32::MAX)
                })
                .max_capacity(self.capacity_bytes)
                .build()
        }))
    }

    async fn get_or_load(
        &self,
        key: CachedObjectKey,
        load: impl Future<Output = Result<CachedItem>>,
    ) -> Result<CachedItem> {
        let Some(cache) = self.cache() else {
            return load.await;
        };
        let entry = cache
            .entry_by_ref(&key)
            .or_try_insert_with(load)
            .await
            .map_err(|err| {
                Error::new(err.kind(), format!("Failed to load {key}")).with_source(err)
            })?;
        if entry.is_fresh() {
            cache.run_pending_tasks().await;
        }
        Ok(entry.into_value())
    }
}

#[async_trait]
impl IcebergMetadataCache for InMemoryMetadataCache {
    async fn manifest(
        &self,
        key: &ManifestKey,
        loader: ManifestLoader<'_>,
    ) -> Result<Arc<Manifest>> {
        let key = CachedObjectKey::Manifest(key.clone());
        let load = async { Ok(CachedItem::Manifest(Arc::new(loader.load().await?))) };
        match self.get_or_load(key, load).await? {
            CachedItem::Manifest(manifest) => Ok(manifest),
            CachedItem::ManifestList(_) => Err(Error::new(
                ErrorKind::Unexpected,
                "cached object for a manifest key is a manifest list",
            )),
        }
    }

    async fn manifest_list(
        &self,
        location: &str,
        loader: ManifestListLoader<'_>,
    ) -> Result<Arc<ManifestList>> {
        let key = CachedObjectKey::ManifestList(location.to_string());
        let load = async { Ok(CachedItem::ManifestList(Arc::new(loader.load().await?))) };
        match self.get_or_load(key, load).await? {
            CachedItem::ManifestList(manifest_list) => Ok(manifest_list),
            CachedItem::Manifest(_) => Err(Error::new(
                ErrorKind::Unexpected,
                "cached object for a manifest list location is a manifest",
            )),
        }
    }

    async fn invalidate_manifest(&self, key: &ManifestKey) {
        if let Some(cache) = self.cache.get() {
            cache
                .invalidate(&CachedObjectKey::Manifest(key.clone()))
                .await;
        }
    }

    async fn invalidate_manifest_list(&self, location: &str) {
        if let Some(cache) = self.cache.get() {
            cache
                .invalidate(&CachedObjectKey::ManifestList(location.to_string()))
                .await;
        }
    }
}

impl CachedObjectKey {
    fn memory_size(&self) -> usize {
        let path = match self {
            CachedObjectKey::ManifestList(location) => location,
            CachedObjectKey::Manifest(key) => &key.path,
        };
        size_of::<Self>() + path.capacity()
    }
}

impl fmt::Display for CachedObjectKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CachedObjectKey::ManifestList(location) => write!(f, "manifest list {location}"),
            CachedObjectKey::Manifest(key) => write!(f, "manifest {}", key.path),
        }
    }
}

impl CachedItem {
    fn memory_size(&self) -> usize {
        match self {
            CachedItem::ManifestList(manifest_list) => {
                size_of::<ManifestList>()
                    + manifest_list
                        .entries()
                        .iter()
                        .map(manifest_file_size)
                        .sum::<usize>()
            }
            CachedItem::Manifest(manifest) => {
                let schema_fields = manifest.metadata().schema().field_id_to_name_map().len();
                size_of::<Manifest>()
                    + schema_fields * ESTIMATED_SCHEMA_FIELD_BYTES
                    + manifest
                        .entries()
                        .iter()
                        .map(|entry| manifest_entry_size(entry))
                        .sum::<usize>()
            }
        }
    }
}

fn manifest_file_size(manifest_file: &ManifestFile) -> usize {
    let partitions = manifest_file.partitions.as_deref().unwrap_or_default();
    size_of::<ManifestFile>()
        + manifest_file.manifest_path.capacity()
        + manifest_file.key_metadata.as_ref().map_or(0, Vec::capacity)
        + partitions
            .iter()
            .map(|summary| {
                size_of::<FieldSummary>()
                    + summary.lower_bound.as_ref().map_or(0, |b| b.len())
                    + summary.upper_bound.as_ref().map_or(0, |b| b.len())
            })
            .sum::<usize>()
}

fn manifest_entry_size(entry: &ManifestEntry) -> usize {
    let file = &entry.data_file;
    let partition = file.partition.fields().iter().map(|value| {
        size_of::<Option<Literal>>()
            + match value {
                Some(Literal::Primitive(literal)) => literal_heap_size(literal),
                _ => 0,
            }
    });
    let bounds = file.lower_bounds.values().chain(file.upper_bounds.values());

    size_of::<ManifestEntryRef>()
        + size_of::<ManifestEntry>()
        + file.file_path.capacity()
        + partition.sum::<usize>()
        + map_heap_size(&file.column_sizes)
        + map_heap_size(&file.value_counts)
        + map_heap_size(&file.null_value_counts)
        + map_heap_size(&file.nan_value_counts)
        + map_heap_size(&file.lower_bounds)
        + map_heap_size(&file.upper_bounds)
        + bounds
            .map(|bound| literal_heap_size(bound.literal()))
            .sum::<usize>()
        + file.key_metadata.as_ref().map_or(0, Vec::capacity)
        + file.split_offsets.as_ref().map_or(0, vec_heap_size)
        + file.equality_ids.as_ref().map_or(0, vec_heap_size)
}

fn literal_heap_size(literal: &PrimitiveLiteral) -> usize {
    match literal {
        PrimitiveLiteral::String(value) => value.capacity(),
        PrimitiveLiteral::Binary(value) => value.capacity(),
        _ => 0,
    }
}

fn vec_heap_size<T>(values: &Vec<T>) -> usize {
    values.capacity() * size_of::<T>()
}

fn map_heap_size<K, V>(map: &HashMap<K, V>) -> usize {
    match map.capacity() {
        0 => 0,
        capacity => (capacity * 8 / 7).next_power_of_two() * (size_of::<(K, V)>() + 1),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::table::Table;
    use crate::test_utils::scan::TableTestFixture;

    async fn fixture_with_cache(cache: &InMemoryMetadataCache) -> (TableTestFixture, Table) {
        let mut fixture = TableTestFixture::new();
        fixture.setup_manifest_files().await;
        let table = table_with_cache(&fixture, cache);
        (fixture, table)
    }

    fn table_with_cache(fixture: &TableTestFixture, cache: &InMemoryMetadataCache) -> Table {
        fixture
            .table
            .clone()
            .into_builder()
            .metadata_cache(Arc::new(cache.clone()))
            .build()
            .unwrap()
    }

    async fn read(table: &Table) -> Result<(Arc<ManifestList>, Arc<Manifest>)> {
        let snapshot = table.metadata().current_snapshot().unwrap();
        let manifest_list = table.manifest_list_reader(snapshot).load().await?;
        let manifest = table
            .manifest_reader()
            .read(&manifest_list.entries()[0])
            .await?;
        Ok((manifest_list, manifest))
    }

    fn delete_files(table: &Table, manifest_list: &ManifestList) {
        let snapshot = table.metadata().current_snapshot().unwrap();
        fs::remove_file(snapshot.manifest_list()).unwrap();
        fs::remove_file(&manifest_list.entries()[0].manifest_path).unwrap();
    }

    #[test]
    fn cache_initializes_once_on_first_use() {
        let original = InMemoryMetadataCache::new(1024);
        let cloned = original.clone();
        let another_clone = original.clone();
        assert!(original.cache.get().is_none());
        drop(original);
        assert!(cloned.cache.get().is_none());
        assert!(another_clone.cache.get().is_none());

        let cache = cloned.cache().unwrap();
        assert!(std::ptr::eq(cache, another_clone.cache().unwrap()));
        assert_eq!(cache.policy().max_capacity(), Some(1024));
    }

    #[tokio::test]
    async fn test_debug_omits_cached_entries() {
        let cache = InMemoryMetadataCache::new(1024 * 1024);
        assert_eq!(
            format!("{cache:?}"),
            "InMemoryMetadataCache { capacity_bytes: 1048576, entry_count: None }"
        );

        let (_fixture, table) = fixture_with_cache(&cache).await;
        read(&table).await.unwrap();
        assert_eq!(
            format!("{cache:?}"),
            "InMemoryMetadataCache { capacity_bytes: 1048576, entry_count: Some(2) }"
        );
    }

    #[tokio::test]
    async fn test_hit_skips_load_and_is_shared_across_tables() {
        let cache = InMemoryMetadataCache::default();
        let (fixture, table) = fixture_with_cache(&cache).await;
        let (manifest_list, manifest) = read(&table).await.unwrap();
        delete_files(&table, &manifest_list);

        let (cached_list, cached_manifest) =
            read(&table_with_cache(&fixture, &cache)).await.unwrap();
        assert!(Arc::ptr_eq(&manifest_list, &cached_list));
        assert!(Arc::ptr_eq(&manifest, &cached_manifest));
    }

    #[tokio::test]
    async fn test_disabled_cache_always_loads() {
        let cache = InMemoryMetadataCache::new(0);
        let (_fixture, table) = fixture_with_cache(&cache).await;
        let (manifest_list, _) = read(&table).await.unwrap();
        delete_files(&table, &manifest_list);

        assert!(read(&table).await.is_err());
        assert!(
            table
                .manifest_reader()
                .read(&manifest_list.entries()[0])
                .await
                .is_err()
        );
        assert!(cache.cache.get().is_none());
    }

    #[tokio::test]
    async fn test_capacity_bounds_decoded_entries() {
        let cache = InMemoryMetadataCache::default();
        let (fixture, table) = fixture_with_cache(&cache).await;
        let (_, manifest) = read(&table).await.unwrap();
        let weight = CachedItem::Manifest(manifest.clone()).memory_size();
        let entries: usize = manifest
            .entries()
            .iter()
            .map(|entry| size_of::<ManifestEntry>() + entry.file_path().len())
            .sum();
        assert!(weight > entries, "{weight} must count entries: {entries}");

        let too_small = InMemoryMetadataCache::new(weight as u64 - 1);
        read(&table_with_cache(&fixture, &too_small)).await.unwrap();
        assert_eq!(
            too_small.cache().unwrap().entry_count(),
            1,
            "only the manifest list fits"
        );
    }
}
