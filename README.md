# handler_template
Это темплейт второго по очереди, но не по популярности способа инференса готовых моделей.
Идея состоит в том, что вы предоставляете API (аналог питоновской функции, только для внешних приложений).
И по этому API другие юзеры/приложения могут обращаться к вашей модели.
Рекомендую посмотреть курс по [FastAPI](https://www.youtube.com/watch?v=JqfbfraMjW8&list=PLeLN0qH0-mCVQKZ8-W1LhxDcVlWtTALCS&ab_channel=%D0%90%D1%80%D1%82%D1%91%D0%BC%D0%A8%D1%83%D0%BC%D0%B5%D0%B9%D0%BA%D0%BE)
И видео по организации кода из [этого плейлиста (видео номер 3 про кодстайл)](https://buildin.ai/bade308d-f219-4787-b914-c754121c05f6#d89b8ede-8dbc-40b6-8247-2df5972c7321)

## BERT Text Classification API

Базовый шаблон для API классификации текста на основе BERT модели.
Вообще не обязательно делать именно классификацию.
По идее так можно заинференсить любую модель

### Структура проекта

```
handler_template/
├── lib/
│   ├── __init__.py
│   ├── clients                # Классы клиентов для взаимодействия с API, базами данных, любыми другими сервисами
│   ├── constants              # Классы констант и просто константы - например ссылки куда то  
│   ├── handlers               # Именно тут будут те самые апишки (ручки)
│   ├── models                 # Классы моделек (например BERT). Здесь находятся классы технического слоя
│   ├── processors             # Классы для процессинга данных      
│   ├── utils                  # Всякое дерьмище вроде регулярок, логирования и тп
│   ├── dto.py                 # Pydantic модели для входных/выходных данных
│   └── main.py                # FastAPI приложение
├── requirements.txt
└── README.md
```

### Установка

```bash
pip install -r requirements.txt
```

### Запуск API сервера

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

После запуска API будет доступен по адресу:
- API: http://localhost:8000
- Документация: http://localhost:8000/docs
- Health check: http://localhost:8000/health

### Использование

#### Через клиент (Python)

```python
from app.client import BERTClassificationClient

# Создание клиента
client = BERTClassificationClient(base_url="http://localhost:8000")

# Классификация текста
response = client.classify("This is a sample text", top_k=3)
print(response.predictions)
```

#### Через HTTP запрос

```bash
curl -X POST "http://localhost:8000/classify" \
     -H "Content-Type: application/json" \
     -d '{"text": "This is a sample text", "top_k": 3}'
```

### Компоненты

1. **BERTClassifier** (`app/bert_model.py`) - класс для работы с BERT моделью
   - Загрузка модели из HuggingFace
   - Предсказание классов для текста
   - Поддержка батч-обработки

2. **BERTClassificationClient** (`app/client.py`) - класс клиента для API
   - Методы для классификации текста
   - Health check
   - Поддержка батч-запросов

3. **Pydantic модели** (`app/models.py`)
   - `TextClassificationRequest` - входные данные
   - `TextClassificationResponse` - выходные данные
   - `ClassificationResult` - результат одного предсказания

### Настройка модели

В файле `app/main.py` можно изменить модель, изменив переменную `model_name` в функции `startup_event()`:

```python
model_name = "cointegrated/rubert-base-cased-nli-threeway"  # для русских текстов
# или
model_name = "distilbert-base-uncased-finetuned-sst-2-english"  # для английских
```
