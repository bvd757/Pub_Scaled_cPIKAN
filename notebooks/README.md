# Практикум: диффузия, Chebyshev KAN и геометрия loss

Откройте [diffusion_geometry_playground.ipynb](diffusion_geometry_playground.ipynb).
Внутри — русские пояснения, формулы, небольшие ячейки, сохранённые результаты и задания.
Можно читать прямо на GitHub без запуска. Все 14 кодовых ячеек проверены последовательным
выполнением на CPU (Python 3.12, PyTorch 2.8.0).

По умолчанию используется CPU и 48 параметров. Время полного выполнения на машине разработки
около 4 секунд; на другом компьютере закладывайте от нескольких секунд до пары минут.
Сеть и выборка учебные: качество большого эксперимента не воспроизводится. После 80 шагов Adam
и 10 шагов Newton ошибка решения может оставаться порядка 1 — это ожидаемо для короткого примера.
Сравнение по шагам не является сравнением по времени.

## Установка с нуля (без окружения автора)

Этот раздел устанавливает **учебный ноутбук для CPU**, а не окружение длительных GPU-экспериментов.
NVIDIA, CUDA, WSL и другой репозиторий не нужны. Создаётся отдельная `.venv-notebook` внутри проекта.

### 1. Подготовить Python и Git

Установите **64-битный Python 3.11 или 3.12** с [python.org](https://www.python.org/downloads/)
и [Git](https://git-scm.com/downloads), затем заново откройте терминал.
Ниже команды рассчитаны на Python 3.11; если установили 3.12, замените `py -3.11` на
`py -3.12`, а `python3.11` на `python3.12` при создании окружения.

Поддерживаемые варианты этой инструкции: Windows x64, Linux x64 и macOS на Apple Silicon.
Для старого Mac с Intel у PyTorch 2.8 нет подходящей официальной macOS-сборки:
используйте Linux-компьютер или удалённое Jupyter-ядро, не заменяя молча версию PyTorch.

### 2. Клонировать репозиторий

В PowerShell на Windows или Terminal на Linux/macOS выполните:

```bash
git clone https://github.com/bvd757/Pub_Scaled_cPIKAN.git
cd Pub_Scaled_cPIKAN
```

Репозиторий публичный: токен для клонирования не нужен.
Если он уже клонирован, перейдите в его папку и выполните `git pull --ff-only`.
Все следующие команды выполняются **из корня репозитория**.

### 3. Создать окружение и установить зависимости

**Windows — PowerShell:**

```powershell
py -3.11 -m venv .venv-notebook
.\.venv-notebook\Scripts\python.exe -m pip install --upgrade pip
.\.venv-notebook\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-notebook\Scripts\python.exe -m pip install "numpy>=1.26,<3" "matplotlib>=3.8,<4" "jupyterlab>=4,<5" "ipykernel>=6,<8"
.\.venv-notebook\Scripts\python.exe -m pip check
.\.venv-notebook\Scripts\python.exe -m jupyter lab notebooks/diffusion_geometry_playground.ipynb
```

Активация окружения не требуется, поэтому менять ExecutionPolicy PowerShell не нужно.

**Linux — bash:**

```bash
python3.11 -m venv .venv-notebook
.venv-notebook/bin/python -m pip install --upgrade pip
.venv-notebook/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv-notebook/bin/python -m pip install "numpy>=1.26,<3" "matplotlib>=3.8,<4" "jupyterlab>=4,<5" "ipykernel>=6,<8"
.venv-notebook/bin/python -m pip check
.venv-notebook/bin/python -m jupyter lab notebooks/diffusion_geometry_playground.ipynb
```

Если в Ubuntu/Debian отсутствует модуль `venv`, установите системный пакет для выбранной
версии Python (например, `python3.11-venv`, если именно Python 3.11 установлен из пакетного менеджера).

**macOS — Apple Silicon:**

```bash
python3.11 -m venv .venv-notebook
.venv-notebook/bin/python -m pip install --upgrade pip
.venv-notebook/bin/python -m pip install torch==2.8.0
.venv-notebook/bin/python -m pip install "numpy>=1.26,<3" "matplotlib>=3.8,<4" "jupyterlab>=4,<5" "ipykernel>=6,<8"
.venv-notebook/bin/python -m pip check
.venv-notebook/bin/python -m jupyter lab notebooks/diffusion_geometry_playground.ipynb
```

Для macOS используется обычный индекс PyPI, для Windows/Linux — CPU-индекс PyTorch.
Команды для версии 2.8 приведены в [официальной инструкции PyTorch](https://pytorch.org/get-started/previous-versions/#v280).
`torchvision`, `torchaudio`, SciPy и пакеты для тюнинга этому ноутбуку не нужны.
PyTorch закреплён на 2.8.0; вспомогательные пакеты ограничены диапазонами версий,
это не полный lock-файл окружения.

### 4. Выполнить ноутбук

JupyterLab откроет браузер. Если браузер не открылся, скопируйте локальный URL из терминала.
Выберите ядро **Python 3 (ipykernel)**. Запускайте ячейки сверху вниз через **Shift+Enter**
или выберите **Kernel → Restart Kernel and Run All Cells**.
Первая ячейка печатает версии Python/PyTorch; во втором разделе оставьте `DEVICE='cpu'`
(в коде это `torch.device('cpu')`). В стандартном примере выводится **48 параметров**.

Если непонятно, какое ядро выбрано, выполните в отдельной ячейке:

```python
import sys
print(sys.executable)
```

Путь должен указывать на `.venv-notebook` этого репозитория. При `ModuleNotFoundError`
сначала проверьте ядро. При сообщении «Откройте ноутбук внутри клонированного ...»
запустите JupyterLab из корня репозитория, как в командах выше.

После закрытия браузера остановите JupyterLab через Ctrl+C в терминале.
Для следующего запуска достаточно перейти в папку проекта и повторить **только последнюю**
команду `... -m jupyter lab ...`; создавать окружение и ставить пакеты заново не нужно.

### Вариант: VS Code вместо браузера

Установите расширения **Python** и **Jupyter**, откройте папку репозитория и файл
`notebooks/diffusion_geometry_playground.ipynb`. В **Select Kernel → Python Environments**
выберите `.venv-notebook/Scripts/python.exe` на Windows или `.venv-notebook/bin/python`
на Linux/macOS. При необходимости укажите полный путь через выбор интерпретатора.

Инструкция проверена по зависимостям и выполнению ячеек на macOS CPU;
чистая установка на Windows/Linux отдельно не прогонялась.

## Существующее экспериментальное окружение автора (не нужно для установки с нуля)

```bash
cd ~/Pub_Scaled_cPIKAN
git pull --ff-only
code notebooks/diffusion_geometry_playground.ipynb
```

В правом верхнем углу ноутбука выберите **Select Kernel → Python Environments** и интерпретатор:
`/home/boris/l0l1-hessian-fresh/.venv/bin/python`.
В VS Code должны быть установлены расширения Python и Jupyter.
Если VS Code сообщает, что в этом окружении отсутствует ipykernel:

```bash
uv pip install --python ~/l0l1-hessian-fresh/.venv/bin/python ipykernel
```

Ноутбук сам ничего не устанавливает. PyTorch переустанавливать не требуется.
Запускайте ячейки сверху вниз (Shift+Enter). Для чистого повторения используйте
**Restart Kernel → Run All**. После изменения ширины/степени/выборки начинайте с перезапуска ядра.
После диагностической секции модель и данные становятся FP64: перед возвратом к обучению также
перезапустите ядро. Код написан так явно, чтобы было видно, где меняется точность.

## Что находится внутри

1. Уравнение диффузии и масштабирование координаты.
2. Полиномы Чебышёва и маленькая сеть, написанные прямо в ноутбуке.
3. Фиксированная выборка, PDE/IC/BC loss, относительная ошибка решения.
4. Короткий Adam; lazy Newton через явно написанный адаптер и рабочий решатель проекта.
5. Плотный гессиан, собственные и сингулярные значения; несколько точек траектории.
6. Направленная третья производная через autograd и проверка конечными разностями.
7. Задания для самостоятельных изменений и чтение JSON большого исследования, если он уже есть.

Для изучения решателя отдельно откройте `Scaled_cPIKAN_Diff/trial011_adaptive_solver.py`,
`trial011_recovery_solver.py`, `incremental_krylov.py`. Учебный адаптер HVP не кэширует граф,
в отличие от рабочего эксперимента: это сделано ради прозрачности кода.
