from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
from typing import Optional

from lib.dto import TextClassificationRequest, TextClassificationResponse
from lib.models.bert_model import BERTClassifier

app = FastAPI(
    title="BERT Toxic Classification API",
    description="API для классификации токсичных комментариев на основе rubert-tiny2 + LoRA",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bert_model: Optional[BERTClassifier] = None


@app.on_event("startup")
async def startup_event():
    global bert_model
    model_name = "cointegrated/rubert-tiny2"
    lora_path = "model_weights"
    bert_model = BERTClassifier(model_name=model_name, lora_weights_path=lora_path)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": bert_model is not None}


@app.post("/classify", response_model=TextClassificationResponse)
async def classify_text(request: TextClassificationRequest):
    if bert_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    
    try:
        start_time = time.time()
        prediction = bert_model.predict(request.text)
        processing_time = time.time() - start_time
        
        response = TextClassificationResponse(
            text=request.text,
            predictions=[
                {"label": prediction["label"], "score": prediction["score"]}
            ],
            processing_time=processing_time
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during classification: {str(e)}")


@app.get("/")
async def root():
    return {
        "message": "BERT Toxic Classification API",
        "docs": "/docs",
        "health": "/health"
    }