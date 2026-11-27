"""Скачать большой датасет из официального архива UCI в папку lab3."""
from pathlib import Path
import shutil
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parent
TARGET = BASE / 'YearPredictionMSD.txt'
URL = 'https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip'

if __name__ == '__main__':
    if TARGET.exists():
        print('Файл уже существует:', TARGET)
    else:
        archive = BASE / 'YearPredictionMSD.download.zip'
        partial = BASE / 'YearPredictionMSD.partial'
        try:
            print('Загрузка из UCI: около 200 МБ, потребуется свободное место для распаковки.')
            with urllib.request.urlopen(URL, timeout=120) as src, archive.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            with zipfile.ZipFile(archive) as zipped:
                member = next(n for n in zipped.namelist() if Path(n).name == TARGET.name)
                with zipped.open(member) as src, partial.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
            if partial.stat().st_size == 0:
                raise ValueError('Получен пустой файл')
            partial.replace(TARGET)
            print('Готово:', TARGET)
        finally:
            archive.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
