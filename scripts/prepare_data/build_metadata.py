import os
import shutil
import sys
import time
import importlib
import argparse
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from easydict import EasyDict as edict
from concurrent.futures import ThreadPoolExecutor
import utils3d

def get_first_directory(path):  
    with os.scandir(path) as it:  
        for entry in it:  
            if entry.is_dir():  
                return entry.name  
    return None

def need_process(key):
    return key in opt.field or opt.field == ['all']

if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--field', type=str, default='all',
                        help='Fields to process, separated by commas')
    parser.add_argument('--from_file', action='store_true',
                        help='Build metadata from file instead of from records of processings.' +
                             'Useful when some processing fail to generate records but file already exists.')
    dataset_utils.add_args(parser)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))

    os.makedirs(opt.output_dir, exist_ok=True)
    os.makedirs(os.path.join(opt.output_dir, 'merged_records'), exist_ok=True)

    opt.field = opt.field.split(',')
    
    timestamp = str(int(time.time()))

    # get file list
    if os.path.exists(os.path.join(opt.output_dir, 'metadata.csv')):
        print('Loading previous metadata...')
        metadata = pd.read_csv(os.path.join(opt.output_dir, 'metadata.csv'))
    else:
        metadata = dataset_utils.get_metadata(**opt)
    metadata.set_index('sha256', inplace=True)
    
    # merge downloaded
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('downloaded_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        if 'local_path' in metadata.columns:
            metadata.update(df, overwrite=True)
        else:
            metadata = metadata.join(df, on='sha256', how='left')
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))
            
    # detect models
    image_models = []
    if os.path.exists(os.path.join(opt.output_dir, 'features')):
        image_models = os.listdir(os.path.join(opt.output_dir, 'features'))
    latent_models = []
    if os.path.exists(os.path.join(opt.output_dir, 'latents')):
        latent_models = os.listdir(os.path.join(opt.output_dir, 'latents'))
    ss_latent_models = []
    if os.path.exists(os.path.join(opt.output_dir, 'ss_latents')):
        ss_latent_models = os.listdir(os.path.join(opt.output_dir, 'ss_latents'))
    print(f'Image models: {image_models}')
    print(f'Latent models: {latent_models}')
    print(f'Sparse Structure latent models: {ss_latent_models}')

    if 'rendered' not in metadata.columns:
        metadata['rendered'] = [False] * len(metadata)
    if 'voxelized' not in metadata.columns:
        metadata['voxelized'] = [False] * len(metadata)
    if 'num_voxels' not in metadata.columns:
        metadata['num_voxels'] = [0] * len(metadata)
    if 'cond_rendered' not in metadata.columns:
        metadata['cond_rendered'] = [False] * len(metadata)
    if 'segmented' not in metadata.columns:
        metadata['segmented'] = [False] * len(metadata)
    if 'segmented_path' not in metadata.columns:
        metadata['segmented_path'] = [None] * len(metadata)
    segmented_v2_defaults = {
        'segmented_v2_available': False,
        'segmented_v2_path': None,
        'segmented_v2_face_count': None,
        'segmented_v2_face_ratio': None,
        'segmented_v2_size_bytes': None,
        'segmented_v2_reason': None,
        'segmented_v2_center_rel_error': None,
        'segmented_v2_extent_rel_error': None,
        'segmented_v2_area_rel_error': None,
        'segmented_v2_num_labels_in': None,
        'segmented_v2_num_labels_out': None,
        'segmented_v2_missing_label_count': None,
        'segmented_v2_exact_label_set_preserved': None,
        'segmented_v2_backend': None,
        'segmented_v2_build_runtime_s': None,
        'segmented_v2_source_face_count': None,
        'segmented_v2_source_size_bytes': None,
    }
    for key, default in segmented_v2_defaults.items():
        if key not in metadata.columns:
            metadata[key] = [default] * len(metadata)
    mesh_simplified_defaults = {
        'mesh_simplified_available': False,
        'mesh_simplified_path': None,
        'mesh_simplified_face_count': None,
        'mesh_simplified_face_ratio': None,
        'mesh_simplified_size_bytes': None,
        'mesh_simplified_speedup_est': None,
        'mesh_simplified_reason': None,
        'mesh_simplified_center_rel_error': None,
        'mesh_simplified_extent_rel_error': None,
        'mesh_simplified_area_rel_error': None,
    }
    for key, default in mesh_simplified_defaults.items():
        if key not in metadata.columns:
            metadata[key] = [default] * len(metadata)
    segment_metadata_defaults = {
        'segment_error': None,
        'segment_log': None,
        'segment_num_labels': None,
        'segment_dominant_frac': None,
        'segment_return_code': None,
        'segment_retry_depth': None,
        'segment_chunk_size': None,
        'segment_chunk_est_input_faces': None,
        'segment_stage_input_s': None,
        'segment_stage_exec_s': None,
        'segment_stage_collect_s': None,
        'segment_stage_total_s': None,
    }
    for key, default in segment_metadata_defaults.items():
        if key not in metadata.columns:
            metadata[key] = [default] * len(metadata)
    semantic_region_defaults = {
        'semantic_regions_available': False,
        'semantic_regions_path': None,
        'semantic_regions_version': None,
        'semantic_regions_num_regions': None,
        'semantic_regions_num_labeled_regions': None,
        'semantic_regions_mean_confidence': None,
        'semantic_regions_min_confidence': None,
        'semantic_regions_max_confidence': None,
        'semantic_regions_alignment_mean_iou': None,
        'semantic_regions_alignment_min_iou': None,
        'semantic_regions_error': None,
    }
    for key, default in semantic_region_defaults.items():
        if key not in metadata.columns:
            metadata[key] = [default] * len(metadata)
    for model in image_models:
        if f'feature_{model}' not in metadata.columns:
            metadata[f'feature_{model}'] = [False] * len(metadata)
    for model in latent_models:
        if f'latent_{model}' not in metadata.columns:
            metadata[f'latent_{model}'] = [False] * len(metadata)
    for model in ss_latent_models:
        if f'ss_latent_{model}' not in metadata.columns:
            metadata[f'ss_latent_{model}'] = [False] * len(metadata)
    
    # merge rendered
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('rendered_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))

    # merge segmented v2 reduction
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('segments_reduced_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))

    # merge mesh reduction
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('mesh_reduced_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))
    # merge prompt variants
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith("prompt_variants_") and f.endswith(".csv")]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index("sha256", inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, "merged_records", f"{timestamp}_{f}"))

    # merge semantic regions
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('semantic_regions_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df = df.drop_duplicates(subset=['sha256'], keep='last')
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))

    # merge aesthetic scores
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('aesthetic_scores_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))
    
    # merge voxelized
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('voxelized_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))
    
    # merge segmented
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('segmented_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))

    # merge cond_rendered
    df_files = [f for f in os.listdir(opt.output_dir) if f.startswith('cond_rendered_') and f.endswith('.csv')]
    df_parts = []
    for f in df_files:
        try:
            df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
        except:
            pass
    if len(df_parts) > 0:
        df = pd.concat(df_parts)
        df.set_index('sha256', inplace=True)
        metadata.update(df, overwrite=True)
        for f in df_files:
            shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))
    
    # merge features
    for model in image_models:
        df_files = [f for f in os.listdir(opt.output_dir) if f.startswith(f'feature_{model}_') and f.endswith('.csv')]
        df_parts = []
        for f in df_files:
            try:
                df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
            except:
                pass
        if len(df_parts) > 0:
            df = pd.concat(df_parts)
            df.set_index('sha256', inplace=True)
            metadata.update(df, overwrite=True)
            for f in df_files:
                shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))
                
    # merge latents
    for model in latent_models:
        df_files = [f for f in os.listdir(opt.output_dir) if f.startswith(f'latent_{model}_') and f.endswith('.csv')]
        df_parts = []
        for f in df_files:
            try:
                df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
            except:
                pass
        if len(df_parts) > 0:
            df = pd.concat(df_parts)
            df.set_index('sha256', inplace=True)
            metadata.update(df, overwrite=True)
            for f in df_files:
                shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))
                
    # merge sparse structure latents
    for model in ss_latent_models:
        df_files = [f for f in os.listdir(opt.output_dir) if f.startswith(f'ss_latent_{model}_') and f.endswith('.csv')]
        df_parts = []
        for f in df_files:
            try:
                df_parts.append(pd.read_csv(os.path.join(opt.output_dir, f)))
            except:
                pass
        if len(df_parts) > 0:
            df = pd.concat(df_parts)
            df.set_index('sha256', inplace=True)
            metadata.update(df, overwrite=True)
            for f in df_files:
                shutil.move(os.path.join(opt.output_dir, f), os.path.join(opt.output_dir, 'merged_records', f'{timestamp}_{f}'))

    # build metadata from files
    if opt.from_file:
        renders_dir = os.path.join(opt.output_dir, 'renders')
        renders_cond_dir = os.path.join(opt.output_dir, 'renders_cond')
        voxels_dir = os.path.join(opt.output_dir, 'voxels')
        segments_dir = os.path.join(opt.output_dir, 'segments')
        segments_v2_dir = os.path.join(opt.output_dir, 'segments_v2')
        semantic_regions_dir = os.path.join(opt.output_dir, 'semantic_regions')
        renders_mesh_simplified = os.path.join(opt.output_dir, 'renders')

        rendered_sha = set()
        if os.path.isdir(renders_dir):
            rendered_sha = {
                d for d in os.listdir(renders_dir)
                if os.path.exists(os.path.join(renders_dir, d, 'transforms.json'))
            }

        cond_rendered_sha = set()
        if os.path.isdir(renders_cond_dir):
            cond_rendered_sha = {
                d for d in os.listdir(renders_cond_dir)
                if os.path.exists(os.path.join(renders_cond_dir, d, 'transforms.json'))
            }

        voxelized_sha = set()
        if os.path.isdir(voxels_dir):
            voxelized_sha = {
                os.path.splitext(f)[0] for f in os.listdir(voxels_dir)
                if f.endswith('.ply')
            }

        segmented_sha = set()
        if os.path.isdir(segments_dir):
            segmented_sha = {
                os.path.splitext(f)[0] for f in os.listdir(segments_dir)
                if f.endswith('.ply')
            }

        segmented_v2_sha = set()
        if os.path.isdir(segments_v2_dir):
            segmented_v2_sha = {
                os.path.splitext(f)[0] for f in os.listdir(segments_v2_dir)
                if f.endswith('.ply')
            }

        simplified_sha = set()
        if os.path.isdir(renders_mesh_simplified):
            simplified_sha = {
                d for d in os.listdir(renders_mesh_simplified)
                if os.path.exists(os.path.join(renders_mesh_simplified, d, 'mesh_simplified.ply'))
            }

        semantic_regions_sha = set()
        if os.path.isdir(semantic_regions_dir):
            semantic_regions_sha = {
                os.path.splitext(f)[0] for f in os.listdir(semantic_regions_dir)
                if f.endswith('.json')
            }

        feature_sha = {}
        for model in image_models:
            model_dir = os.path.join(opt.output_dir, 'features', model)
            if os.path.isdir(model_dir):
                feature_sha[model] = {
                    os.path.splitext(f)[0] for f in os.listdir(model_dir)
                    if f.endswith('.npz')
                }
            else:
                feature_sha[model] = set()

        latent_sha = {}
        for model in latent_models:
            model_dir = os.path.join(opt.output_dir, 'latents', model)
            if os.path.isdir(model_dir):
                latent_sha[model] = {
                    os.path.splitext(f)[0] for f in os.listdir(model_dir)
                    if f.endswith('.npz')
                }
            else:
                latent_sha[model] = set()

        ss_latent_sha = {}
        for model in ss_latent_models:
            model_dir = os.path.join(opt.output_dir, 'ss_latents', model)
            if os.path.isdir(model_dir):
                ss_latent_sha[model] = {
                    os.path.splitext(f)[0] for f in os.listdir(model_dir)
                    if f.endswith('.npz')
                }
            else:
                ss_latent_sha[model] = set()

        def worker(sha256):
            updates = {}
            try:
                rendered = bool(metadata.at[sha256, 'rendered'])
                voxelized = bool(metadata.at[sha256, 'voxelized'])
                cond_rendered = bool(metadata.at[sha256, 'cond_rendered'])
                segmented = bool(metadata.at[sha256, 'segmented'])

                if need_process('rendered') and not rendered and sha256 in rendered_sha:
                    rendered = True
                    updates['rendered'] = True

                if need_process('voxelized') and rendered and not voxelized and sha256 in voxelized_sha:
                    try:
                        pts = utils3d.io.read_ply(os.path.join(voxels_dir, f'{sha256}.ply'))[0]
                        voxelized = True
                        updates['voxelized'] = True
                        updates['num_voxels'] = len(pts)
                    except Exception:
                        pass

                if need_process('cond_rendered') and not cond_rendered and sha256 in cond_rendered_sha:
                    updates['cond_rendered'] = True

                if need_process('segmented') and not segmented and rendered and sha256 in segmented_sha:
                    updates['segmented'] = True
                    updates['segmented_path'] = os.path.join('segments', f'{sha256}.ply')

                segmented_v2_requested = (
                    need_process('segmented_v2_available')
                    or need_process('segmented_v2_face_count')
                    or need_process('segmented_v2_reason')
                )
                if segmented_v2_requested and sha256 in segmented_v2_sha:
                    seg_v2_path = os.path.join(segments_v2_dir, f'{sha256}.ply')
                    try:
                        updates['segmented_v2_available'] = True
                        updates['segmented_v2_path'] = os.path.join('segments_v2', f'{sha256}.ply')
                        updates['segmented_v2_size_bytes'] = int(os.path.getsize(seg_v2_path))
                    except Exception:
                        pass

                if need_process('mesh_simplified_available') and sha256 in simplified_sha:
                    updates['mesh_simplified_available'] = True
                    updates['mesh_simplified_path'] = os.path.join('renders', sha256, 'mesh_simplified.ply')

                semantic_requested = (
                    need_process('semantic_regions_available')
                    or need_process('semantic_regions_num_regions')
                    or need_process('semantic_regions_num_labeled_regions')
                    or need_process('semantic_regions_mean_confidence')
                    or need_process('semantic_regions_alignment_mean_iou')
                )
                if semantic_requested and sha256 in semantic_regions_sha:
                    semantic_path = os.path.join(semantic_regions_dir, f'{sha256}.json')
                    try:
                        with open(semantic_path, 'r', encoding='utf-8') as f:
                            semantic_payload = json.load(f)
                        semantic_summary = semantic_payload.get('summary', {})
                        updates['semantic_regions_available'] = True
                        updates['semantic_regions_path'] = os.path.join('semantic_regions', f'{sha256}.json')
                        updates['semantic_regions_version'] = semantic_payload.get('schema_version')
                        updates['semantic_regions_num_regions'] = semantic_summary.get('num_regions')
                        updates['semantic_regions_num_labeled_regions'] = semantic_summary.get('num_labeled_regions')
                        updates['semantic_regions_mean_confidence'] = semantic_summary.get('mean_confidence')
                        updates['semantic_regions_min_confidence'] = semantic_summary.get('min_confidence')
                        updates['semantic_regions_max_confidence'] = semantic_summary.get('max_confidence')
                        updates['semantic_regions_alignment_mean_iou'] = semantic_summary.get('alignment_mean_iou')
                        updates['semantic_regions_alignment_min_iou'] = semantic_summary.get('alignment_min_iou')
                        updates['semantic_regions_error'] = None
                    except Exception as e:
                        updates['semantic_regions_available'] = False
                        updates['semantic_regions_error'] = str(e)

                for model in image_models:
                    col = f'feature_{model}'
                    has_feature = bool(metadata.at[sha256, col])
                    if need_process(col) and not has_feature and rendered and voxelized and sha256 in feature_sha[model]:
                        updates[col] = True

                for model in latent_models:
                    col = f'latent_{model}'
                    has_latent = bool(metadata.at[sha256, col])
                    if need_process(col) and not has_latent and rendered and voxelized and sha256 in latent_sha[model]:
                        updates[col] = True

                for model in ss_latent_models:
                    col = f'ss_latent_{model}'
                    has_ss_latent = bool(metadata.at[sha256, col])
                    if need_process(col) and not has_ss_latent and voxelized and sha256 in ss_latent_sha[model]:
                        updates[col] = True
            except Exception as e:
                print(f'Error processing {sha256}: {e}')
            return sha256, updates

        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor,              tqdm(total=len(metadata), desc='Building metadata') as pbar:
            for sha256, updates in executor.map(worker, metadata.index):
                for key, value in updates.items():
                    metadata.at[sha256, key] = value
                pbar.update()

    # statistics
    metadata.to_csv(os.path.join(opt.output_dir, 'metadata.csv'))
    num_downloaded = metadata['local_path'].count() if 'local_path' in metadata.columns else 0
    with open(os.path.join(opt.output_dir, 'statistics.txt'), 'w') as f:
        f.write('Statistics:\n')
        f.write(f'  - Number of assets: {len(metadata)}\n')
        f.write(f'  - Number of assets downloaded: {num_downloaded}\n')
        f.write(f'  - Number of assets rendered: {metadata["rendered"].sum()}\n')
        f.write(f'  - Number of assets voxelized: {metadata["voxelized"].sum()}\n')
        f.write(f'  - Number of assets segmented: {metadata["segmented"].sum()}\n')
        f.write(f'  - Number of assets with segmented v2 meshes: {metadata["segmented_v2_available"].sum()}\n')
        f.write(f'  - Number of assets with simplified meshes: {metadata["mesh_simplified_available"].sum()}\n')
        f.write(f'  - Number of assets with semantic regions: {metadata["semantic_regions_available"].sum()}\n')
        if len(image_models) != 0:
            f.write(f'  - Number of assets with image features extracted:\n')
            for model in image_models:
                f.write(f'    - {model}: {metadata[f"feature_{model}"].sum()}\n')
        if len(latent_models) != 0:
            f.write(f'  - Number of assets with latents extracted:\n')
            for model in latent_models:
                f.write(f'    - {model}: {metadata[f"latent_{model}"].sum()}\n')
        if len(ss_latent_models) != 0:
            f.write(f'  - Number of assets with sparse structure latents extracted:\n')
            for model in ss_latent_models:
                f.write(f'    - {model}: {metadata[f"ss_latent_{model}"].sum()}\n')
        f.write(f'  - Number of assets with captions: {metadata["captions"].count()}\n')
        f.write(f'  - Number of assets with image conditions: {metadata["cond_rendered"].sum()}\n')
        
    with open(os.path.join(opt.output_dir, 'statistics.txt'), 'r') as f:
        print(f.read())
