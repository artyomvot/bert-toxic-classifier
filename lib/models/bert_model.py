import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from typing import List, Dict, Optional


class BERTClassifier:
    """Класс для работы с дообученной через LoRA моделью бинарной классификации"""
    
    def __init__(
        self, 
        model_name: str = "cointegrated/rubert-tiny2",
        lora_weights_path: str = "model_weights",
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lora_weights_path = lora_weights_path
        self._load_model()
    
    def _load_model(self) -> None:
        print(f"Загрузка базовой модели {self.model_name}...")
        base_model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
        
        )
        base_model.config.id2label = {0: "not_toxic", 1: "toxic"}
        
        print(f"Загрузка LoRA-адаптера из {self.lora_weights_path}...")
        self.model = PeftModel.from_pretrained(base_model, self.lora_weights_path)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Загрузка токенизатора...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        print(f"Модель загружена на устройство: {self.device}")

    def predict(self, text: str) -> Dict:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probs, dim=-1).item()
            score = probs[0][predicted_class].item()
        
        label = self.model.config.id2label[predicted_class]
        
        return {"label": label, "score": score}
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results