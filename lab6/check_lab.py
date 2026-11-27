"""Проверка разделения данных, реальной заморозки/разморозки и загрузки модели."""
import json
import hashlib

import numpy as np
import pandas as pd

from common import DATA, RESULTS, keras, load_split
from p3_predict import predict_image

frame = pd.read_csv(DATA / 'split.csv')
assert frame.sha256.is_unique
assert all(hashlib.sha256((DATA / row.path).read_bytes()).hexdigest() == row.sha256
           for row in frame.itertuples())
assert frame.groupby('split').label.nunique().eq(10).all()
info = json.loads((RESULTS / 'training_info.json').read_text(encoding='utf-8'))
assert info['frozen_backbone_unchanged'] and info['finetuned_backbone_changed']
assert info['finetuned']['trainable_parameters'] > info['head']['trainable_parameters']
X, y, test_frame = load_split('test')
model = keras.models.load_model(RESULTS / 'monkeys.keras', compile=False)
before = model.predict(X[:3], verbose=0)
assert before.shape == (3, 10)
assert np.isfinite(before).all() and np.allclose(before.sum(axis=1), 1, atol=1e-5)
model.save(RESULTS / 'reload_check.keras')
loaded = keras.models.load_model(RESULTS / 'reload_check.keras', compile=False)
assert np.allclose(before, loaded.predict(X[:3], verbose=0), atol=1e-5)
single = predict_image(DATA / test_frame.iloc[0].path)
assert np.allclose(single, before[0], atol=1e-5)
saved = np.load(RESULTS / 'test_probabilities.npy')
# На GPU сравниваем вероятности при том же размере пакета, что при оценке.
same_batch = model.predict(X[:32], batch_size=32, verbose=0)[:3]
assert np.allclose(saved[:3], same_batch, atol=1e-5)
assert np.array_equal(saved[:3].argmax(axis=1), before.argmax(axis=1))
(RESULTS / 'reload_check.keras').unlink()
print('Проверки пройдены: выборки, изменение весов, сохранение, загрузка и отдельный файл.')
