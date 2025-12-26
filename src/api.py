"""
Stratos Signal Engine - FastAPI Service

Provides REST API endpoints for:
- Running daily screening
- Analyzing individual assets
- Retrieving signals and reports
"""

import os
import sys
from typing import Dict, List, Optional
from datetime import date, datetime
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from signal_engine import SignalEngine
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Stratos Signal Engine",
    description="AI-powered technical analysis and signal detection for medium to long-term trading setups",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global engine instance
engine: Optional[SignalEngine] = None


# ============================================================================
# Pydantic Models
# ============================================================================

class ScreeningRequest(BaseModel):
    symbols: Optional[List[str]] = Field(None, description="Symbols to screen (None = all)")
    date: Optional[str] = Field(None, description="Date to screen (YYYY-MM-DD)")
    top_n: int = Field(50, description="Number of top candidates for AI analysis")
    min_attention_score: float = Field(10, description="Minimum attention score")
    save_to_db: bool = Field(True, description="Save results to database")


class AnalysisRequest(BaseModel):
    symbol: str = Field(..., description="Asset symbol to analyze")
    detailed: bool = Field(True, description="Include detailed AI analysis")


class SignalResponse(BaseModel):
    symbol: str
    attention_score: float
    primary_signal: str
    direction: str
    conviction: float
    thesis: str


class ScreeningResponse(BaseModel):
    date: str
    total_screened: int
    signals_generated: int
    top_signals: List[SignalResponse]
    status: str


class AnalysisResponse(BaseModel):
    symbol: str
    date: str
    attention_score: float
    primary_signal: str
    direction: str
    conviction: float
    thesis: str
    analysis: Optional[str] = None
    features: Dict


class HealthResponse(BaseModel):
    status: str
    database: str
    ai_filter: str
    timestamp: str


# ============================================================================
# Startup/Shutdown
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize the signal engine on startup."""
    global engine
    try:
        engine = SignalEngine(
            ai_model='gemini-3-pro',
            use_ai=True,
            verbose=True
        )
        print("✓ Signal Engine initialized")
    except Exception as e:
        print(f"Warning: Engine initialization with AI failed: {e}")
        engine = SignalEngine(use_ai=False, verbose=True)


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check service health and component status."""
    return HealthResponse(
        status="healthy",
        database="connected" if engine and engine.db else "disconnected",
        ai_filter="available" if engine and engine.ai_filter else "unavailable",
        timestamp=datetime.now().isoformat()
    )


@app.post("/screen", response_model=ScreeningResponse)
async def run_screening(request: ScreeningRequest, background_tasks: BackgroundTasks):
    """
    Run daily screening pipeline.
    
    This endpoint triggers the full screening process:
    1. Calculate technicals for all symbols
    2. Identify top candidates by attention score
    3. Run AI analysis on top candidates
    4. Store results in database
    """
    if not engine:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    
    try:
        all_features, ai_analyses = engine.run_daily_screening(
            symbols=request.symbols,
            date_str=request.date,
            top_n=request.top_n,
            min_attention_score=request.min_attention_score,
            save_to_db=request.save_to_db
        )
        
        # Convert AI analyses to response format
        top_signals = []
        for analysis in ai_analyses[:20]:
            top_signals.append(SignalResponse(
                symbol=analysis.symbol,
                attention_score=analysis.attention_score,
                primary_signal=analysis.primary_signal,
                direction=analysis.direction,
                conviction=analysis.conviction,
                thesis=analysis.thesis
            ))
        
        return ScreeningResponse(
            date=request.date or date.today().isoformat(),
            total_screened=len(all_features),
            signals_generated=len(ai_analyses),
            top_signals=top_signals,
            status="completed"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_asset(request: AnalysisRequest):
    """
    Analyze a single asset in detail.
    
    Returns comprehensive technical analysis and AI-generated insights.
    """
    if not engine:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    
    try:
        analysis = engine.analyze_single_asset(
            request.symbol,
            detailed=request.detailed
        )
        
        if not analysis:
            raise HTTPException(status_code=404, detail=f"No data found for {request.symbol}")
        
        return AnalysisResponse(
            symbol=analysis.symbol,
            date=date.today().isoformat(),
            attention_score=analysis.attention_score,
            primary_signal=analysis.primary_signal,
            direction=analysis.direction,
            conviction=analysis.conviction,
            thesis=analysis.thesis,
            analysis=analysis.analysis,
            features=analysis.key_features
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/signals")
async def get_signals(
    date: Optional[str] = Query(None, description="Filter by date (YYYY-MM-DD)"),
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    direction: Optional[str] = Query(None, description="Filter by direction (bullish/bearish)"),
    signal_type: Optional[str] = Query(None, description="Filter by signal type"),
    limit: int = Query(50, description="Maximum results")
):
    """
    Retrieve stored signals with optional filters.
    """
    if not engine or not engine.db:
        raise HTTPException(status_code=503, detail="Database not available")
    
    try:
        signals = engine.db.get_signals(
            date_str=date,
            symbol=symbol,
            direction=direction,
            signal_type=signal_type,
            limit=limit
        )
        return {"signals": signals, "count": len(signals)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/technicals/{symbol}")
async def get_technicals(
    symbol: str,
    date: Optional[str] = Query(None, description="Specific date (YYYY-MM-DD)"),
    days: int = Query(1, description="Number of days to retrieve")
):
    """
    Retrieve stored technical data for a symbol.
    """
    if not engine or not engine.db:
        raise HTTPException(status_code=503, detail="Database not available")
    
    try:
        technicals = engine.db.get_technicals(
            symbol=symbol.upper(),
            date_str=date,
            days_back=days
        )
        
        if not technicals:
            raise HTTPException(status_code=404, detail=f"No data found for {symbol}")
        
        return {"symbol": symbol.upper(), "data": technicals}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/report")
async def get_daily_report(
    date: Optional[str] = Query(None, description="Report date (YYYY-MM-DD)"),
    top_n: int = Query(20, description="Number of top signals to include")
):
    """
    Generate a daily report of top signals.
    """
    if not engine:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    
    try:
        report = engine.get_daily_report(date_str=date, top_n=top_n)
        return report
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/top-attention")
async def get_top_attention(
    date: Optional[str] = Query(None, description="Date (YYYY-MM-DD)"),
    limit: int = Query(50, description="Maximum results"),
    min_score: float = Query(0, description="Minimum attention score")
):
    """
    Get assets with highest attention scores.
    """
    if not engine or not engine.db:
        raise HTTPException(status_code=503, detail="Database not available")
    
    try:
        date_str = date or str(date.today())
        results = engine.db.get_top_attention_scores(
            date_str=date_str,
            limit=limit,
            min_score=min_score
        )
        return {"date": date_str, "results": results, "count": len(results)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Main
# ============================================================================

def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the FastAPI server."""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
