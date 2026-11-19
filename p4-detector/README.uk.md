# Проєкт 4: власний детектор

Корови в загонах, вид із дрона: 78 фото, 2330 рамок. Nano-детектор вивчає їх за кілька хвилин на безплатній
відеокарті. А далі йде частина, яка справді вчить: читати, де він помиляється.

## Запусти

Натренована модель уже лежить у `models/cows-n.onnx`, тож ці дві команди не потребують тренування:

```bash
uv run python p4-detector/tiles.py
uv run python p4-detector/worst.py
```

Щоб натренувати свою, відкрий
[`train.ipynb` у Colab](https://colab.research.google.com/github/ChuprinaDaria/wawtech-2026-lab/blob/main/p4-detector/train.ipynb):
він запускає ті самі скрипти на безплатній відеокарті. Або тренуй на своїй машині:

```bash
uv sync --extra train
uv run python p4-detector/train.py --epochs 3
```

Три проходи даними показують, що цикл крутиться. Повні шістдесят займають близько десяти хвилин на
відеокарті й години без неї.

## Що маєш побачити

`tiles.py` рахує пікселі на справжніх рамках:

```
2330 cows on 78 frames of 1600x1200
whole frame squeezed to 640 px: the narrow side of a cow is 11 px (median)
tiles of 640 px:               the narrow side of a cow is 28 px (median)
tiles per frame: 6, starting at x [0, 480, 960] and y [0, 560]
```

`worst.py` перевіряє модель на шістнадцяти фото, яких вона не бачила під час тренування:

```
16 held-out frames, tile by tile, confidence threshold 0.25
found 466, missed 20, false alarms 61
precision 0.88  recall 0.96  F1 0.92  average precision 0.95
the twenty worst tiles: runs/worst.png
```

Відкрий `runs/worst.png`. М'ятна рамка це знайдена корова, рожева це пропущена, жовта це рамка, під якою
корови нема. Подивись, на чому сидять жовті: пікап, бак із кормом, тінь біля паркану. Моделі ніхто не
казав, що це не корови, бо ніхто не розмічає те, чого нема.

Тепер дай тій самій моделі цілий кадр, стиснутий до 640 px, як його отримала б мережа без плиток:
`uv run python p4-detector/worst.py --no-tiles`. Повнота падає з 0,96 до 0,71. Модель та сама. Корови
втратили пікселі.

## Тепер зміни сама

1. **Натренуй без плиток.** `uv run python p4-detector/train.py --no-tiles --name whole`, потім
   `uv run python p4-detector/worst.py --model runs/whole/cows-n.onnx --no-tiles`. Вийшло, коли поясниш
   різницю між двома моделями тими двома числами, які надрукував `tiles.py`.
2. **Роздай фото випадково.** Лабораторія відкладає на перевірку останні шістнадцять фото польоту.
   `uv run python p4-detector/train.py --split random --name random` відкладає шістнадцять випадкових.
   Порівняй останню таблицю обох тренувань, потім відкрий поруч `DJI_0138.jpg` і `DJI_0139.jpg` із
   `data/cows/images`. Вийшло, коли скажеш, який із двох результатів ти показала б замовникові й чому.
3. **Продовж на теплових авто.** Візьми модель корів і тренуй її далі на інших даних:
   `uv run python p4-detector/train.py --data thermal --weights runs/cows/weights/best.pt --name thermal`.
   Потім знову спитай її про корів: `uv run python p4-detector/worst.py --model runs/thermal/thermal-n.onnx`.
   Вийшло, коли скажеш, що сталося з коровами і що ти зробила б, щоб зберегти обидва вміння.

## Готово, коли

Маєш одну сторінку, `runs/worst.png`, з підрахунками й двадцятьма плитками, де помилилась твоя власна
модель, і можеш назвати, у яких саме місцях вона хибить.

## Читай

Розділи 7, 8 і 9 карти [«Уся картина»](https://chuprinadaria.github.io/wawtech-2026-roadmap/).

## Усередині

`tiles.py` ріже кадри на плитки й складає детекції назад. `score.py` вирішує, яка рамка знайшла яку корову.
`train.py` єдиний файл, якому потрібні бібліотеки для тренування. `worst.py` читає помилки. `train.ipynb`
кличе ті самі скрипти в Colab.

Усі фото показують одне подвір'я в один день, див. `data/CREDITS.md`. Числа вище кажуть, наскільки добре
модель знає це подвір'я. Про іншу ферму вони не кажуть нічого.

Перевірено на: Linux x86_64, Windows і macOS на Apple Silicon, автоматичними тестами. Тренування запускалось
на Linux з відеокартою. Ноутбук у Colab ще не запускався.
