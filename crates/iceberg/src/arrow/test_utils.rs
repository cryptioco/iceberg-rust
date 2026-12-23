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
use std::fs::File;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::basic::Compression;
use parquet::bloom_filter::Sbbf;
use parquet::encryption::decrypt::FileDecryptionProperties;
use parquet::encryption::encrypt::FileEncryptionProperties;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::properties::WriterProperties;

use crate::cache::ParquetMetadataCache;

/// Writes `batch` to `path` as a Parquet file encrypted with `key` and `aad_prefix`.
pub(crate) fn write_encrypted_parquet(
    path: &str,
    batch: &RecordBatch,
    key: &[u8],
    aad_prefix: Option<&[u8]>,
) {
    let mut builder = FileEncryptionProperties::builder(key.to_vec());
    if let Some(aad) = aad_prefix {
        builder = builder.with_aad_prefix(aad.to_vec());
    }
    let encryption_properties = builder.build().unwrap();

    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .with_file_encryption_properties(encryption_properties)
        .build();

    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).unwrap();
    writer.write(batch).expect("Writing batch");
    writer.close().unwrap();
}

/// Reads the Parquet file at `path` encrypted with `key` and `aad_prefix`, returning
/// all record batches.
pub(crate) fn read_encrypted_parquet(
    path: &str,
    key: &[u8],
    aad_prefix: Option<&[u8]>,
) -> Vec<RecordBatch> {
    let mut builder = FileDecryptionProperties::builder(key.to_vec());
    if let Some(aad) = aad_prefix {
        builder = builder.with_aad_prefix(aad.to_vec());
    }
    let options =
        ArrowReaderOptions::new().with_file_decryption_properties(builder.build().unwrap());

    let file = File::open(path).unwrap();
    ParquetRecordBatchReaderBuilder::try_new_with_options(file, options)
        .unwrap()
        .build()
        .unwrap()
        .map(|b| b.unwrap())
        .collect()
}

/// An unbounded [`ParquetMetadataCache`] that counts its hits.
#[derive(Debug, Default)]
pub(crate) struct MapMetadataCache {
    pub(crate) metadata: Mutex<HashMap<String, Arc<ParquetMetaData>>>,
    pub(crate) bloom_filters: Mutex<HashMap<(String, u64), Arc<Sbbf>>>,
    pub(crate) metadata_hits: AtomicUsize,
    pub(crate) bloom_filter_hits: AtomicUsize,
}

#[async_trait]
impl ParquetMetadataCache for MapMetadataCache {
    async fn get_metadata(&self, path: &str) -> Option<Arc<ParquetMetaData>> {
        let hit = self.metadata.lock().unwrap().get(path).cloned();
        self.metadata_hits
            .fetch_add(hit.is_some().into(), Ordering::Relaxed);
        hit
    }

    async fn insert_metadata(&self, path: &str, metadata: Arc<ParquetMetaData>) {
        self.metadata
            .lock()
            .unwrap()
            .insert(path.to_string(), metadata);
    }

    async fn get_bloom_filter(&self, path: &str, offset: u64) -> Option<Arc<Sbbf>> {
        let key = (path.to_string(), offset);
        let hit = self.bloom_filters.lock().unwrap().get(&key).cloned();
        self.bloom_filter_hits
            .fetch_add(hit.is_some().into(), Ordering::Relaxed);
        hit
    }

    async fn insert_bloom_filter(&self, path: &str, offset: u64, bloom_filter: Arc<Sbbf>) {
        self.bloom_filters
            .lock()
            .unwrap()
            .insert((path.to_string(), offset), bloom_filter);
    }
}
