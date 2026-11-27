"""Подготовка данных: архив Kaggle, JPEG 224x224, контроль дублей, train/val/test."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from common import CLASSES, DATA, RESULTS, SEED

URL = 'https://www.kaggle.com/api/v1/datasets/download/slothkong/10-monkey-species'


def main(archive=None):
    DATA.mkdir(exist_ok=True)
    if (DATA / 'split.csv').exists():
        print('Данные уже подготовлены:', DATA)
        return
    archive = Path(archive) if archive else DATA / 'download.zip'
    if not archive.exists():
        print('Скачивание исходного архива Kaggle — около 574 МБ...', flush=True)
        with urllib.request.urlopen(URL, timeout=120) as response, archive.open('wb') as out:
            shutil.copyfileobj(response, out)
    rows = []
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            source = PurePosixPath(item.filename)
            if source.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue
            if source.parent.name not in [c[0] for c in CLASSES]:
                continue
            origin = 'test' if 'validation' in source.parts else 'train' if 'training' in source.parts else None
            if origin is None:
                continue
            label = int(source.parent.name[1:])
            # Не распаковываем пути архива: строим безопасное имя из своих полей.
            relative = Path('images') / origin / source.parent.name / f'{len(rows):05d}.jpg'
            target = DATA / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(io.BytesIO(zipped.read(item))) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                image.resize((224, 224), Image.Resampling.BILINEAR).save(target, quality=95)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            rows.append(dict(path=relative.as_posix(), label=label, origin=origin,
                             source_file=item.filename, sha256=digest))
    frame = pd.DataFrame(rows)
    if frame.empty or frame.label.nunique() != 10:
        raise ValueError('В архиве не найдены десять классов training/validation')
    if frame.groupby('sha256').label.nunique().max() > 1:
        raise ValueError('Одинаковые изображения имеют разные классы')
    original_count = len(frame)
    # Сохраняем официальный test; копии из train удаляем из списка обучения.
    frame = frame.sort_values('origin', kind='stable').drop_duplicates('sha256').copy()
    frame['split'] = frame.origin
    rng = np.random.default_rng(SEED)
    for label in range(10):
        indices = frame.index[(frame.origin == 'train') & (frame.label == label)].to_numpy()
        if len(indices) < 10:
            raise ValueError(f'Слишком мало обучающих изображений класса {label}')
        selected = rng.permutation(indices)[:round(len(indices) * 0.2)]
        frame.loc[selected, 'split'] = 'val'
    frame = frame.sort_values(['split', 'label', 'path']).reset_index(drop=True)
    assert frame.sha256.is_unique
    assert frame.groupby('split').label.nunique().eq(10).all()
    frame.to_csv(DATA / 'split.csv', index=False, encoding='utf-8')
    counts = pd.crosstab(frame.label, frame['split']).reindex(columns=['train', 'val', 'test'])
    counts.to_csv(RESULTS / 'class_counts.csv')
    info = dict(source_url=URL, archive_images=original_count, usable_images=len(frame),
                exact_duplicates_removed=original_count-len(frame), prepared_size=224,
                model_input_size=160, split_sizes=frame['split'].value_counts().to_dict(),
                seed=SEED, duplicate_check='SHA256 prepared JPEG; near duplicates not checked')
    (RESULTS / 'data_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(CLASSES, columns=['folder', 'scientific_name', 'russian_name']).to_csv(
        DATA / 'classes.csv', index=False, encoding='utf-8-sig')
    print(counts)
    print(info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', help='Путь к уже скачанному архиву Kaggle')
    main(parser.parse_args().archive)
