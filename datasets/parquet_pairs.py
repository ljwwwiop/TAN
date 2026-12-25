"""Read embedded CUHK-PEDES images once, preserving every caption row."""
from hashlib import sha256
from pathlib import Path


def read_pairs(directory):
    import pyarrow.parquet as pq

    images = {}
    pairs = []
    for shard in sorted(Path(directory).glob('train-*.parquet')):
        for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=512, columns=['image', 'text']):
            for row in batch.to_pylist():
                data = (row['image'] or {}).get('bytes')
                text = row['text']
                if not data or not isinstance(text, str) or not text.strip():
                    raise ValueError(f'{shard}: missing embedded image or caption at pair {len(pairs)}')
                key = sha256(data).digest()
                # The same filename can refer to different images across sources.
                image_id, data = images.setdefault(key, (len(images), data))
                pairs.append((-1, image_id, data, text))
    if not pairs:
        raise ValueError(f'No training pairs in {directory}')
    return pairs


# These four paths lose the camera directory in the supplied train shards.
# Both views carry the same caption pool. Match the verified original bytes.
_CAMERA_DIGESTS = {
    'cam_a/339_90.bmp': '0fce4040d3df1931715713aeb28ed55a8126240c030f983eb0b8a47729cdd53f',
    'cam_b/339_90.bmp': 'be60ab7cb14c652582b0b1de7c0af0b917507737f9cad547df4e590c2fccae92',
    'cam_a/000_45.bmp': 'bb262baf94dfe52d711013f79225baee100cc49ff7680efcfebd0eda21298063',
    'cam_b/000_45.bmp': '73891dcd7e67ac0d8a2b9b21d17cc088cdc1793869eb87245e9c6321037069ba',
}


def training_images(directory, annotations):
    """Use train shards only for image bytes. JSON defines the caption pairs."""
    import pyarrow.parquet as pq
    from collections import defaultdict

    candidates = defaultdict(dict)
    for shard in sorted(directory.glob('train-*.parquet')):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=['image']):
            for image in batch.column(0).to_pylist():
                data = image['bytes']
                name = Path(image['path']).name
                candidates[name].setdefault(sha256(data).hexdigest(), data)

    sources = {}
    for anno in annotations:
        path = anno['file_path']
        matches = candidates[Path(path).name]
        if len(matches) == 1:
            sources[path] = next(iter(matches.values()))
        elif _CAMERA_DIGESTS.get(path) in matches:
            sources[path] = matches[_CAMERA_DIGESTS[path]]
        else:
            raise ValueError(f'{path}: expected one training image, found {len(matches)} in {directory}')
    return sources
