import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import pandas as pd

# Patch: objaverse uses multiprocessing.Pool, which fails with "cannot pickle
# '_io.BufferedReader'" when workers raise exceptions. Use thread-based Pool
# for single-process case so results stay in same process (no pickling).
import multiprocessing
if not hasattr(multiprocessing, '_pool_patched'):
    _OriginalPool = multiprocessing.Pool
    def _Pool(processes=None, *args, **kwargs):
        if processes == 1:
            from multiprocessing.dummy import Pool as ThreadPool
            return ThreadPool(1, *args, **kwargs)
        return _OriginalPool(processes, *args, **kwargs)
    multiprocessing.Pool = _Pool
    multiprocessing._pool_patched = True

# Patch: add retries for transient HF connection errors (Connection reset, etc.)
import urllib.request
import urllib.error
if not hasattr(urllib.request, '_urlopen_retry_patched'):
    import time
    _original_urlopen = urllib.request.urlopen

    def _is_retryable(e):
        if isinstance(e, (ConnectionResetError, ConnectionError, OSError)):
            return True
        if isinstance(e, urllib.error.URLError) and isinstance(
            getattr(e, 'reason', None), (ConnectionResetError, ConnectionError, OSError)
        ):
            return True
        return False

    def _urlopen_with_retry(url, *args, max_retries=5, **kwargs):
        for attempt in range(max_retries):
            try:
                return _original_urlopen(url, *args, **kwargs)
            except Exception as e:
                if _is_retryable(e) and attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # 1s, 2s, 4s, 8s
                else:
                    raise

    urllib.request.urlopen = _urlopen_with_retry
    urllib.request._urlopen_retry_patched = True

import objaverse.xl as oxl
from utils import get_file_hash


def add_args(parser: argparse.ArgumentParser):
    parser.add_argument('--source', type=str, default='sketchfab',
                        help='Data source to download annotations from (github, sketchfab)')
    parser.add_argument('--processes', type=int, default=1,
                        help='Download processes. Use 4-8 to avoid HF rate limits; 32+ often causes connection resets.')


def get_metadata(source, **kwargs):
    if source == 'sketchfab':
        metadata = pd.read_csv("hf://datasets/JeffreyXiang/TRELLIS-500K/ObjaverseXL_sketchfab.csv")
    elif source == 'github':
        metadata = pd.read_csv("hf://datasets/JeffreyXiang/TRELLIS-500K/ObjaverseXL_github.csv")
    else:
        raise ValueError(f"Invalid source: {source}")
    return metadata
        

def download(metadata, output_dir, **kwargs):    
    os.makedirs(os.path.join(output_dir, 'raw'), exist_ok=True)

    # download annotations
    annotations = oxl.get_annotations()
    annotations = annotations[annotations['sha256'].isin(metadata['sha256'].values)]
    
    # download and render objects
    # processes=1 avoids "cannot pickle '_io.BufferedReader'" multiprocessing error
    file_paths = oxl.download_objects(
        annotations,
        download_dir=os.path.join(output_dir, "raw"),
        save_repo_format="zip",
        processes=kwargs.get('processes', 1),
    )
    
    downloaded = {}
    metadata = metadata.set_index("file_identifier")
    for k, v in file_paths.items():
        sha256 = metadata.loc[k, "sha256"]
        downloaded[sha256] = os.path.relpath(v, output_dir)

    return pd.DataFrame(downloaded.items(), columns=['sha256', 'local_path'])


def foreach_instance(metadata, output_dir, func, max_workers=None, desc='Processing objects') -> pd.DataFrame:
    import os
    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm
    import tempfile
    import zipfile
    
    # load metadata
    metadata = metadata.to_dict('records')

    # processing objects
    records = []
    max_workers = max_workers or os.cpu_count()
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor, \
            tqdm(total=len(metadata), desc=desc) as pbar:
            def worker(metadatum):
                try:
                    local_path = metadatum['local_path']
                    sha256 = metadatum['sha256']
                    if local_path.startswith('raw/github/repos/'):
                        path_parts = local_path.split('/')
                        file_name = os.path.join(*path_parts[5:])
                        zip_file = os.path.join(output_dir, *path_parts[:5])
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                                zip_ref.extractall(tmp_dir)
                            file = os.path.join(tmp_dir, file_name)
                            record = func(file, sha256)
                    else:
                        file = os.path.join(output_dir, local_path)
                        record = func(file, sha256)
                    if record is not None:
                        records.append(record)
                    pbar.update()
                except Exception as e:
                    print(f"Error processing object {sha256}: {e}")
                    pbar.update()
            
            executor.map(worker, metadata)
            executor.shutdown(wait=True)
    except:
        print("Error happened during processing.")
        
    return pd.DataFrame.from_records(records)
