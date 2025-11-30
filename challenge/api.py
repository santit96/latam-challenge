import logging
from contextlib import asynccontextmanager

import fastapi
from fastapi import HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from challenge.delay_detection_service import predict_delay
from challenge.model import DelayModel, DelayModelError
from challenge.schemas import PredictRequest, PredictResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: fastapi.FastAPI):
    """Load model on startup."""
    logger.info("Loading model on startup...")
    app.state.model = DelayModel()
    try:
        app.state.model.load_model()
        logger.info("Model loaded successfully")
    except DelayModelError as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.warning(
            "Application will start without a trained model. Predictions will fail until model is available."
        )
    yield


app = fastapi.FastAPI(lifespan=lifespan)


@app.exception_handler(ValidationError)
async def validation_exception_handler(request: fastapi.Request, exc: ValidationError):
    """Handle Pydantic validation errors."""
    logger.error(f"Validation error: {exc.errors()}")
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": exc.errors()})


@app.get("/health", status_code=200)
async def get_health() -> dict:
    return {"status": "OK"}


@app.post("/predict", status_code=200, response_model=PredictResponse)
async def post_predict(body: PredictRequest, request: fastapi.Request) -> PredictResponse:
    """
    Predict flight delays based on flight data.

    Args:
        body: Request containing list of flights to predict
        request: FastAPI request object to access app state

    Returns:
        PredictResponse: Predictions for each flight (0 for no delay, 1 for delay)

    Raises:
        HTTPException: 422 for validation errors
        HTTPException: 500 for model errors or unexpected server errors
    """
    try:
        flights_data = [flight.model_dump() for flight in body.flights]
        predictions = predict_delay(request.app.state.model, flights_data)
        return PredictResponse(predict=predictions)
    except DelayModelError as e:
        logger.error(f"Model error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="There was an error with the prediction model"
        )
