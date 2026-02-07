"""
HIKMA AI API - FastAPI Backend
Provides AI-powered message improvement and scenario generation for the HIKMA learning platform.
"""

import logging
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

from ai.message_model import improve_message
from ai.game_model import generate_scenario

# Optional .env support (local development)
try:
    import os as _os
    from pathlib import Path as _Path
    from dotenv import load_dotenv
    # Always load .env relative to this file's directory, not CWD
    _env_path = _Path(__file__).resolve().parent / ".env"
    load_dotenv(_env_path)
    print(f"Loaded .env from: {_env_path} (exists={_env_path.exists()})")
    print(f"GEMINI_API_KEY set: {bool(_os.getenv('GEMINI_API_KEY', '').strip())}")
except Exception as _e:
    print(f"dotenv not loaded: {_e}")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models - Request & Response Validation
# ============================================================================

class MessageRequest(BaseModel):
    """Request model for message improvement endpoint."""
    message: str = Field(
        ..., 
        min_length=1, 
        max_length=1000,
        description="The message to improve (1-1000 characters)"
    )
    
    @validator('message')
    def validate_message(cls, v):
        """Validate that message is not just whitespace."""
        if not v or not v.strip():
            raise ValueError('Message cannot be empty or only whitespace')
        return v.strip()


class MessageResponse(BaseModel):
    """Response model for message improvement."""
    success: bool = Field(..., description="Whether the operation was successful")
    original: str = Field(..., description="The original message")
    improved: str = Field(..., description="The improved message")
    is_toxic: bool = Field(..., description="Whether toxicity was detected")
    confidence: float = Field(..., description="Toxicity detection confidence score")
    error: Optional[str] = Field(None, description="Error message if operation failed")


class ScenarioResponse(BaseModel):
    """Response model for scenario response option."""
    text: str = Field(..., description="Response option text")
    isGood: bool = Field(..., description="Whether this is a positive response")


class ScenarioData(BaseModel):
    """Response model for scenario generation."""
    success: bool = Field(..., description="Whether the operation was successful")
    scenarioText: str = Field(..., description="The generated scenario text")
    responses: List[ScenarioResponse] = Field(..., description="List of response options")
    error: Optional[str] = Field(None, description="Error message if operation failed")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    service: str = Field(..., description="Service name")
    version: str = Field(..., description="API version")
    ai_backend: Optional[str] = Field(None, description="Which AI backend is active (cohere or local)")


class ErrorResponse(BaseModel):
    """Standard error response model."""
    success: bool = Field(False, description="Always false for errors")
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Additional error details")


# ============================================================================
# FastAPI Application Setup with Lifespan Events
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    Handles model preloading and resource cleanup.
    """
    # Startup: Log service initialization
    logger.info("🚀 HIKMA AI API starting up...")
    logger.info("Models will be loaded lazily on first request")
    
    yield
    
    # Shutdown: Cleanup if needed
    logger.info("🛑 HIKMA AI API shutting down...")


app = FastAPI(
    title="HIKMA AI API",
    description="AI-powered message improvement and scenario generation for educational purposes",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# ============================================================================
# CORS Middleware - Enable React Frontend Communication
# ============================================================================

# Configure CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",      # React development server
        "http://localhost:19006",     # Expo web
        "http://localhost:8081",      # React Native Metro
        "http://127.0.0.1:3000",
        "http://127.0.0.1:19006",
        # Add your production domains here:
        # "https://yourdomain.com",
        # "https://www.yourdomain.com"
    ],
    allow_credentials=True,
    allow_methods=["*"],              # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],              # Allow all headers
)


# ============================================================================
# Exception Handlers
# ============================================================================

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle validation errors."""
    logger.warning(f"Validation error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error="Validation Error",
            detail=str(exc)
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle unexpected errors gracefully."""
    logger.error(f"Unexpected error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal Server Error",
            detail="An unexpected error occurred. Please try again later."
        ).dict()
    )


# ============================================================================
# API Routes
# ============================================================================

@app.get(
    "/",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Root endpoint - Health check"
)
async def root():
    """
    Root endpoint for basic health check.
    Returns service status and version information.
    """
    return HealthResponse(
        status="online",
        service="HIKMA AI API",
        version="1.0.0"
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Detailed health check"
)
async def health_check():
    """
    Comprehensive health check endpoint.
    Use this to verify the API is running and accessible.
    """
    import os
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    backend = "gemini" if gemini_key else "none (GEMINI_API_KEY missing)"
    logger.info("Health check requested")
    return HealthResponse(
        status="healthy",
        service="HIKMA AI API",
        version="1.0.0",
        ai_backend=backend
    )


@app.post(
    "/improve",
    response_model=MessageResponse,
    status_code=status.HTTP_200_OK,
    tags=["Message Improvement"],
    summary="Improve message tone and content",
    responses={
        200: {"description": "Message successfully improved"},
        422: {"description": "Invalid input data", "model": ErrorResponse},
        500: {"description": "Internal server error", "model": ErrorResponse}
    }
)
async def improve(data: MessageRequest):
    """
    Improve a message by detecting toxic/negative language and rewriting it.
    
    This endpoint:
    - Detects toxic or negative language
    - Rewrites messages to be polite, constructive, and respectful
    - Ensures output differs from input
    - Returns toxicity analysis and confidence score
    
    **Parameters:**
    - **message**: The text message to improve (1-1000 characters)
    
    **Returns:**
    - Original and improved messages
    - Toxicity detection results
    - Success status and error details if applicable
    """
    try:
        logger.info(f"Improving message: {data.message[:50]}...")
        
        # Call the AI model
        from fastapi.concurrency import run_in_threadpool

        result = await run_in_threadpool(improve_message, data.message)
        
        # Check if the model returned a success status
        if not result.get('success', True):
            logger.warning(f"Model returned failure: {result.get('error', 'Unknown error')}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get('error', 'Failed to improve message')
            )
        
        # Return successful response
        response = MessageResponse(
            success=True,
            original=result.get('original', data.message),
            improved=result.get('improved', data.message),
            is_toxic=result.get('is_toxic', False),
            confidence=result.get('confidence', 0.0)
        )
        
        logger.info(f"Message improved successfully (toxic: {response.is_toxic})")
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        # Log and handle unexpected errors
        logger.error(f"Error improving message: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process message: {str(e)}"
        )


@app.get(
    "/scenario",
    response_model=ScenarioData,
    status_code=status.HTTP_200_OK,
    tags=["Scenario Generation"],
    summary="Generate learning scenario",
    responses={
        200: {"description": "Scenario successfully generated"},
        500: {"description": "Internal server error", "model": ErrorResponse}
    }
)
async def scenario():
    """
    Generate an educational scenario for empathy and social skills learning.
    
    This endpoint:
    - Creates a realistic social interaction scenario
    - Provides multiple response options
    - Indicates which responses demonstrate empathy and good social skills
    
    **Returns:**
    - Generated scenario text
    - List of response options with correctness indicators
    - Success status and error details if applicable
    """
    try:
        logger.info("Generating scenario...")
        
        # Call the AI model
        result = generate_scenario()
        
        # Validate the response structure
        if not result or 'scenarioText' not in result:
            logger.error("Invalid scenario response from model")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to generate valid scenario"
            )
        
        # Return successful response
        response = ScenarioData(
            success=True,
            scenarioText=result.get('scenarioText', ''),
            responses=[
                ScenarioResponse(**resp) for resp in result.get('responses', [])
            ]
        )
        
        logger.info("Scenario generated successfully")
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        # Log and handle unexpected errors
        logger.error(f"Error generating scenario: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate scenario: {str(e)}"
        )


# ============================================================================
# Development Server Runner
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    # Run the development server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,          # Auto-reload on code changes
        log_level="info"
    )
