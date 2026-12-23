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

//! Cache management for Iceberg.

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::ParquetMetaData;

use crate::Result;
pub use crate::io::object_cache::{InMemoryMetadataCache, ManifestKey};
use crate::spec::{Manifest, ManifestList, ManifestListLoader, ManifestLoader};

/// A trait for caching in-memory objects of given type.
///
/// # Notes
///
/// ObjectCache will store deeply nested objects, such as `Manifest`,
/// which contains `Schema`. Please ensure that the cache stores the
/// object in memory as-is, without attempting to serialize it, as
/// serialization could be extremely expensive.
pub trait ObjectCache<K, V>: Send + Sync {
    /// Gets an object from the cache by its key.
    fn get(&self, key: &K) -> Option<V>;
    /// Sets an object in the cache with the given key and value.
    fn set(&self, key: K, value: V);
}

/// A trait for caching different in-memory objects used by iceberg.
///
/// # Notes
///
/// ObjectCache will store deeply nested objects, such as `Manifest`,
/// which contains `Schema`. Please ensure that the cache stores the
/// object in memory as-is, without attempting to serialize it, as
/// serialization could be extremely expensive.
pub trait ObjectCacheProvide: Send + Sync {
    /// Gets a cache for manifests.
    fn manifest_cache(&self) -> &dyn ObjectCache<String, Arc<Manifest>>;
    /// Gets a cache for manifest lists.
    fn manifest_list_cache(&self) -> &dyn ObjectCache<String, Arc<ManifestList>>;
}

/// CacheProvider is a type alias for a thread-safe reference-counted pointer to a CacheProvide trait object.
pub type ObjectCacheProvider = Arc<dyn ObjectCacheProvide>;

/// Caches manifests and manifest lists, and decides how to load the ones it does not hold.
///
/// Set it with [`TableBuilder::metadata_cache`](crate::table::TableBuilder::metadata_cache).
/// Entries are keyed by file path, so paths must be unique across the tables sharing a cache.
#[async_trait]
pub trait IcebergMetadataCache: Debug + Send + Sync {
    /// Returns the manifest identified by `key`, using `loader` if it is not cached.
    async fn manifest(
        &self,
        key: &ManifestKey,
        loader: ManifestLoader<'_>,
    ) -> Result<Arc<Manifest>>;
    /// Returns the manifest list at `location`, using `loader` if it is not cached.
    async fn manifest_list(
        &self,
        location: &str,
        loader: ManifestListLoader<'_>,
    ) -> Result<Arc<ManifestList>>;
    /// Drops the manifest identified by `key`, whose file was deleted.
    async fn invalidate_manifest(&self, key: &ManifestKey);
    /// Drops the manifest list at `location`, whose file was deleted.
    async fn invalidate_manifest_list(&self, location: &str);
}

/// A shared [`IcebergMetadataCache`].
pub type IcebergMetadataCacheRef = Arc<dyn IcebergMetadataCache>;

/// Caches decoded Parquet metadata of immutable data files, shared by every scan.
///
/// Entries are keyed by file path, so paths must be unique across the tables sharing a cache.
#[async_trait]
pub trait ParquetMetadataCache: Debug + Send + Sync {
    /// Returns the footer, with its page index if the file has one, of the file at `path`.
    async fn get_metadata(&self, path: &str) -> Option<Arc<ParquetMetaData>>;
    /// Caches the footer and page index of the file at `path`.
    async fn insert_metadata(&self, path: &str, metadata: Arc<ParquetMetaData>);
    /// Returns the bloom filter stored at `offset` in the file at `path`.
    async fn get_bloom_filter(&self, path: &str, offset: u64) -> Option<Arc<Sbbf>>;
    /// Caches the bloom filter stored at `offset` in the file at `path`.
    async fn insert_bloom_filter(&self, path: &str, offset: u64, bloom_filter: Arc<Sbbf>);
}

/// A shared [`ParquetMetadataCache`].
pub type ParquetMetadataCacheRef = Arc<dyn ParquetMetadataCache>;

#[cfg(test)]
mod tests {
    use super::*;

    struct _TestDynCompatibleForObjectCache(Arc<dyn ObjectCache<String, Arc<Manifest>>>);
    struct _TestDynCompatibleForObjectCacheProvider(ObjectCacheProvider);
    struct _TestDynCompatibleForIcebergMetadataCache(IcebergMetadataCacheRef);
    struct _TestDynCompatibleForParquetMetadataCache(ParquetMetadataCacheRef);
}
