from pathlib import Path
import os.path as op
from typing import List

from utils.iotools import read_json
from utils.paths import DATASET_DIR, DATASET_NAME
from .bases import BaseDataset


class CUHKPEDES(BaseDataset):
    """
    CUHK-PEDES

    Reference:
    Person Search With Natural Language Description (CVPR 2017)

    URL: https://openaccess.thecvf.com/content_cvpr_2017/html/Li_Person_Search_With_CVPR_2017_paper.html

    Dataset statistics:
    ### identities: 13003
    ### images: 40206,  (train)  (test)  (val)
    ### captions: 
    ### 9 images have more than 2 captions
    ### 4 identity have only one image

    annotation format: 
    [{'split', str,
      'captions', list,
      'file_path', str,
      'processed_tokens', list,
      'id', int}...]
    """
    dataset_dir = DATASET_NAME

    def __init__(self, root=str(DATASET_DIR), verbose=True):
        super(CUHKPEDES, self).__init__()
        root = Path(root)
        for candidate in (root, root / DATASET_NAME, root / DATASET_NAME / DATASET_NAME):
            if (candidate / 'caption_all.json').is_file() or (candidate / 'reid_raw.json').is_file():
                root = candidate
                break
        self.dataset_dir = str(root)
        self.img_dir = str(root / 'imgs')
        if (root / 'caption_all.json').is_file() and (root / 'split_by_path.json').is_file():
            self.anno_path = str(root / 'caption_all.json')
        else:
            self.anno_path = str(root / 'reid_raw.json')
        shards = Path(self.dataset_dir) / 'data'
        self.train_only = not op.isfile(self.anno_path)
        self.val = self.test = None
        self.sources = {}
        if self.train_only and not any(shards.glob('train-*.parquet')):
            raise FileNotFoundError(f"Missing {self.anno_path} and training Parquet files in {shards}")
        if self.train_only:
            from .parquet_pairs import read_pairs
            self.train = read_pairs(shards)
            self.train_id_container = set()
            if verbose:
                self.logger.info("CUHK-PEDES Parquet: %d images, %d pairs. "
                                 "No person IDs or evaluation splits.",
                                 1 + max(row[1] for row in self.train), len(self.train))
            return
        self.logger.info("CUHK-PEDES annotations: %s, images: %s", self.anno_path, self.img_dir)
        self.train_annos, self.test_annos, self.val_annos = self._split_anno(self.anno_path)
        if not self.train_annos:
            raise ValueError("No CUHK-PEDES training annotations")
        splits = {'train': self.train_annos, 'val': self.val_annos, 'test': self.test_annos}
        image_root = Path(self.img_dir)
        available = {str(f.relative_to(image_root)) for d in image_root.iterdir()
                     if d.is_dir() for f in d.iterdir()} if image_root.is_dir() else set()
        missing = {}
        for split, rows in splits.items():
            missing[split] = [a for a in rows if a['file_path'] not in available]
        if missing['train'] and not any(shards.glob('train-*.parquet')):
            raise FileNotFoundError(f"Missing {len(missing['train'])} training images, "
                                    f"including {missing['train'][0]['file_path']} under {self.img_dir}")
        if missing['train']:
            from .parquet_pairs import training_images
            self.sources = training_images(shards, missing['train'])
        self.train, self.train_id_container = self._process_anno(self.train_annos, training=True)
        if verbose:
            self.logger.info("JSON train: %d identities, %d images (%d from Parquet), %d pairs",
                             len(self.train_id_container), len(self.train_annos), len(self.sources), len(self.train))
        for split in ('val', 'test'):
            rows = splits[split]
            if not rows or missing[split]:
                self.logger.warning("%s disabled: %d/%d images missing under %s",
                                    split, len(missing[split]), len(rows), self.img_dir)
                if not rows or split == 'test':
                    continue
                # Keep val annotations so new images can be detected between epochs.
            dataset, ids = self._process_anno(rows)
            setattr(self, split, dataset)
            setattr(self, split + '_id_container', ids)
        if verbose and self.val and self.test:
            self.show_dataset_info()

    def _split_anno(self, anno_path: str):
        train_annos, test_annos, val_annos = [], [], []
        annos = read_json(anno_path)
        if Path(anno_path).name == 'caption_all.json':
            splits = read_json(Path(self.dataset_dir) / 'split_by_path.json')
            if len(annos) != len(splits) or {a['file_path'] for a in annos} != splits.keys():
                raise ValueError("caption_all.json and split_by_path.json have different images")
            identities = {}
            for anno in annos:
                split = splits[anno['file_path']]
                if identities.setdefault(anno['id'], split) != split:
                    raise ValueError(f"CUHK identity {anno['id']} crosses splits")
                anno['split'] = split
        for anno in annos:
            if anno['split'] == 'train':
                train_annos.append(anno)
            elif anno['split'] == 'test':
                test_annos.append(anno)
            elif anno['split'] == 'val':
                val_annos.append(anno)
            else:
                raise ValueError(f"Unknown CUHK split: {anno['split']}")
        return train_annos, test_annos, val_annos

  
    def _process_anno(self, annos: List[dict], training=False):
        pid_container = set()
        if training:
            dataset = []
            pid_index = {pid: i for i, pid in enumerate(sorted({int(a['id']) for a in annos}))}
            image_id = 0
            for anno in annos:
                pid = pid_index[int(anno['id'])]
                pid_container.add(pid)
                path = anno['file_path']
                img_path = self.sources.get(path, op.join(self.img_dir, path))
                captions = anno['captions']
                for caption in captions:
                    dataset.append((pid, image_id, img_path, caption))
                image_id += 1
            for idx, pid in enumerate(pid_container):
                assert idx == pid, f"idx: {idx} and pid: {pid} are not match"
            return dataset, pid_container
        else:
            dataset = {}
            img_paths = []
            captions = []
            image_pids = []
            caption_pids = []
            for anno in annos:
                pid = int(anno['id'])
                pid_container.add(pid)
                img_path = op.join(self.img_dir, anno['file_path'])
                img_paths.append(img_path)
                image_pids.append(pid)
                caption_list = anno['captions']
                for caption in caption_list:
                    captions.append(caption)
                    caption_pids.append(pid)
            dataset = {
                "image_pids": image_pids,
                "img_paths": img_paths,
                "caption_pids": caption_pids,
                "captions": captions
            }
            return dataset, pid_container
