"""
AI Filtering Layer v2 for Stratos Signal Engine

Improved version with:
- Structured JSON output with full metadata
- Token tracking and latency measurement
- Prompt versioning
- Enhanced error handling
"""

import os
import json
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict, field
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv

from prompts.ta_agent_system_prompt import get_system_prompt

load_dotenv()


@dataclass
class AIAnalysisResult:
    """Structured AI analysis result with full metadata."""
    symbol: str
    attention_score: float
    primary_signal: str
    direction: str
    conviction: float
    thesis: str
    
    # Full analysis JSON (for storage)
    analysis_json: Dict = field(default_factory=dict)
    
    # Metadata
    model: str = ""
    prompt_version: str = "2.0"
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    
    # Additional extracted fields
    key_features: Dict = field(default_factory=dict)
    supporting_signals: List[str] = field(default_factory=list)
    risk_factors: List[str] = field(default_factory=list)


class AIFilterV2:
    """
    Enhanced AI filtering layer with structured output and versioning.
    """
    
    PROMPT_VERSION = "2.0"
    
    MODELS = {
        'gemini-3-pro': {
            'model_id': 'gemini-3-pro-preview',
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'api_key_env': 'GEMINI_API_KEY',
            'max_tokens': 4096,
        },
        'gemini-3-flash': {
            'model_id': 'gemini-3-flash-preview',
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'api_key_env': 'GEMINI_API_KEY',
            'max_tokens': 4096,
        },
        'gemini-2.5-flash': {
            'model_id': 'gemini-2.5-flash',
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'api_key_env': 'GEMINI_API_KEY',
            'max_tokens': 4096,
        },
        'gpt-4.1-mini': {
            'model_id': 'gpt-4.1-mini',
            'base_url': None,
            'api_key_env': 'OPENAI_API_KEY',
            'max_tokens': 4096,
        },
    }
    
    def __init__(
        self,
        model: str = 'gemini-3-flash',
        verbose: bool = False
    ):
        """Initialize the AI filter."""
        self.model_name = model
        self.model_config = self.MODELS.get(model, self.MODELS['gemini-3-flash'])
        self.verbose = verbose
        self.client = self._create_client()
        self.system_prompt = get_system_prompt(compact=False)
    
    def _create_client(self) -> OpenAI:
        """Create OpenAI client."""
        api_key = os.getenv(self.model_config['api_key_env'])
        if not api_key:
            raise ValueError(f"API key not found: {self.model_config['api_key_env']}")
        
        kwargs = {'api_key': api_key}
        if self.model_config['base_url']:
            kwargs['base_url'] = self.model_config['base_url']
        
        return OpenAI(**kwargs)
    
    def analyze_candidates(
        self,
        candidates: List[Dict],
        universe_context: Optional[str] = None,
        max_results: int = 10
    ) -> Tuple[List[AIAnalysisResult], Dict]:
        """
        Analyze candidates and return structured results with metadata.
        
        Returns:
            Tuple of (results list, metadata dict)
        """
        if not candidates:
            return [], {}
        
        prompt = self._build_screening_prompt(candidates, universe_context)
        
        start_time = time.time()
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_config['model_id'],
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.model_config['max_tokens'],
                temperature=0.3,
            )
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            # Extract token counts
            tokens_in = response.usage.prompt_tokens if response.usage else 0
            tokens_out = response.usage.completion_tokens if response.usage else 0
            
            content = response.choices[0].message.content
            
            # Parse response
            analyses = self._parse_response(content, candidates)
            
            # Add metadata to each result
            for analysis in analyses:
                analysis.model = self.model_config['model_id']
                analysis.prompt_version = self.PROMPT_VERSION
                analysis.tokens_in = tokens_in
                analysis.tokens_out = tokens_out
                analysis.latency_ms = latency_ms
            
            # Sort by conviction
            analyses.sort(key=lambda x: x.conviction, reverse=True)
            
            metadata = {
                'model': self.model_config['model_id'],
                'prompt_version': self.PROMPT_VERSION,
                'tokens_in': tokens_in,
                'tokens_out': tokens_out,
                'latency_ms': latency_ms,
                'candidates_count': len(candidates),
                'results_count': len(analyses),
                'timestamp': datetime.now().isoformat(),
            }
            
            return analyses[:max_results], metadata
            
        except Exception as e:
            if self.verbose:
                print(f"Error during analysis: {e}")
            raise
    
    def analyze_single(
        self,
        symbol: str,
        features: Dict,
        include_detailed: bool = True
    ) -> AIAnalysisResult:
        """Analyze a single asset with full metadata."""
        
        prompt = self._build_single_prompt(symbol, features, include_detailed)
        
        start_time = time.time()
        
        response = self.client.chat.completions.create(
            model=self.model_config['model_id'],
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_tokens=self.model_config['max_tokens'],
            temperature=0.3,
        )
        
        latency_ms = int((time.time() - start_time) * 1000)
        tokens_in = response.usage.prompt_tokens if response.usage else 0
        tokens_out = response.usage.completion_tokens if response.usage else 0
        
        content = response.choices[0].message.content
        result = self._parse_single_response(symbol, features, content)
        
        result.model = self.model_config['model_id']
        result.prompt_version = self.PROMPT_VERSION
        result.tokens_in = tokens_in
        result.tokens_out = tokens_out
        result.latency_ms = latency_ms
        
        return result
    
    def _build_screening_prompt(
        self,
        candidates: List[Dict],
        universe_context: Optional[str]
    ) -> str:
        """Build screening prompt with enhanced structure."""
        
        context = f"Universe: {universe_context}\n\n" if universe_context else ""
        
        candidates_text = []
        for c in candidates:
            symbol = c.get('symbol', 'UNKNOWN')
            
            features_summary = {
                'attention_score': c.get('attention_score'),
                'attention_components': c.get('attention_score_components'),
                'trend_regime': c.get('trend_regime'),
                'roc_20': round(c.get('roc_20', 0) or 0, 4),
                'droc_20': round(c.get('droc_20', 0) or 0, 4),
                'vel_ema_5': round(c.get('vel_ema_5', 0) or 0, 4),
                'accel_ema_5': round(c.get('accel_ema_5', 0) or 0, 6),
                'accel_z_20': round(c.get('accel_z_20', 0) or 0, 2),
                'bb_width_pctile': round(c.get('bb_width_pctile', 0) or 0, 1),
                'squeeze_flag': c.get('squeeze_flag'),
                'squeeze_release': c.get('squeeze_release'),
                'rvol_20': round(c.get('rvol_20', 0) or 0, 2),
                'dist_52w_high': round(c.get('dist_52w_high', 0) or 0, 3),
                'dist_52w_low': round(c.get('dist_52w_low', 0) or 0, 3),
                # Cross-sectional ranks
                'cs_rank_roc_20': c.get('cs_rank_roc_20'),
                'cs_rank_attention_score': c.get('cs_rank_attention_score'),
                'cs_unusualness': c.get('cs_unusualness'),
                # Active signals
                'signals': [
                    k.replace('signal_', '') for k, v in c.items()
                    if k.startswith('signal_') and v
                ]
            }
            
            features_summary = {k: v for k, v in features_summary.items() if v is not None}
            candidates_text.append(f"### {symbol}\n```json\n{json.dumps(features_summary, indent=2)}\n```")
        
        prompt = f"""{context}Analyze these {len(candidates)} candidates for medium-term setups.

{chr(10).join(candidates_text)}

For each asset worth attention, provide structured analysis:

```json
[
  {{
    "symbol": "XYZ",
    "attention_score": 45,
    "primary_signal": "momentum_inflection",
    "direction": "bullish",
    "conviction": 0.85,
    "thesis": "One-line thesis explaining the setup",
    "supporting_signals": ["squeeze_release", "rs_breakout"],
    "risk_factors": ["Low volume", "Sector weakness"],
    "key_levels": {{"support": 100.0, "resistance": 120.0}}
  }}
]
```

Rules:
- Only include assets that warrant attention (conviction > 0.5)
- Rank by conviction (highest first)
- Consider cross-sectional ranks (cs_rank_*) for "vs peers" context
- Flag if accel_z_20 shows significant turn (crossing from <-0.3 to >+0.3)
- Omit assets with no compelling signal"""

        return prompt
    
    def _build_single_prompt(
        self,
        symbol: str,
        features: Dict,
        detailed: bool
    ) -> str:
        """Build single asset analysis prompt."""
        
        features_json = json.dumps(features, indent=2, default=str)
        
        prompt = f"""Analyze {symbol} with these features:

```json
{features_json}
```

Provide:
1. **Regime Assessment**: Trend, volatility state, volume behavior
2. **Signal Analysis**: Active signals, strength, supporting/conflicting evidence
3. **Momentum Dynamics**: Velocity, acceleration, inflection potential
4. **Actionable Insight**: Is this a "pay attention" moment?

Structured output:
```json
{{
  "attention_score": <-100 to 100>,
  "primary_signal": "<signal_type>",
  "direction": "<bullish/bearish/neutral>",
  "conviction": <0.0 to 1.0>,
  "thesis": "<one-line thesis>",
  "supporting_signals": ["<signal1>", "<signal2>"],
  "risk_factors": ["<risk1>", "<risk2>"]
}}
```"""
        
        return prompt
    
    def _parse_response(
        self,
        content: str,
        candidates: List[Dict]
    ) -> List[AIAnalysisResult]:
        """Parse AI response into structured results."""
        
        analyses = []
        
        try:
            start = content.find('[')
            end = content.rfind(']') + 1
            
            if start >= 0 and end > start:
                json_str = content[start:end]
                parsed = json.loads(json_str)
                
                # Create lookup for candidate features
                candidate_map = {c.get('symbol'): c for c in candidates}
                
                for item in parsed:
                    symbol = item.get('symbol', '')
                    features = candidate_map.get(symbol, {})
                    
                    analysis = AIAnalysisResult(
                        symbol=symbol,
                        attention_score=float(item.get('attention_score', 0)),
                        primary_signal=item.get('primary_signal', 'unknown'),
                        direction=item.get('direction', 'neutral'),
                        conviction=float(item.get('conviction', 0)),
                        thesis=item.get('thesis', ''),
                        analysis_json=item,
                        key_features={
                            'roc_20': features.get('roc_20'),
                            'droc_20': features.get('droc_20'),
                            'rvol_20': features.get('rvol_20'),
                            'bb_width_pctile': features.get('bb_width_pctile'),
                            'trend_regime': features.get('trend_regime'),
                        },
                        supporting_signals=item.get('supporting_signals', []),
                        risk_factors=item.get('risk_factors', []),
                    )
                    analyses.append(analysis)
                    
        except json.JSONDecodeError as e:
            if self.verbose:
                print(f"JSON parse error: {e}")
        
        return analyses
    
    def _parse_single_response(
        self,
        symbol: str,
        features: Dict,
        content: str
    ) -> AIAnalysisResult:
        """Parse single asset response."""
        
        # Extract JSON from response
        try:
            start = content.find('{')
            end = content.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = content[start:end]
                parsed = json.loads(json_str)
                
                return AIAnalysisResult(
                    symbol=symbol,
                    attention_score=float(parsed.get('attention_score', 0)),
                    primary_signal=parsed.get('primary_signal', 'unknown'),
                    direction=parsed.get('direction', 'neutral'),
                    conviction=float(parsed.get('conviction', 0)),
                    thesis=parsed.get('thesis', ''),
                    analysis_json=parsed,
                    key_features={
                        'roc_20': features.get('roc_20'),
                        'droc_20': features.get('droc_20'),
                        'rvol_20': features.get('rvol_20'),
                    },
                    supporting_signals=parsed.get('supporting_signals', []),
                    risk_factors=parsed.get('risk_factors', []),
                )
        except Exception as e:
            if self.verbose:
                print(f"Parse error: {e}")
        
        # Fallback
        return AIAnalysisResult(
            symbol=symbol,
            attention_score=features.get('attention_score', 0),
            primary_signal='unknown',
            direction='neutral',
            conviction=0.0,
            thesis='Analysis failed',
        )


def create_signal_from_analysis(
    analysis: AIAnalysisResult,
    asset_id: int,
    features: Dict
) -> Dict:
    """
    Create a DailySignalV2-compatible dict from AI analysis.
    
    Returns dict ready for database insertion.
    """
    from datetime import date
    
    return {
        'asset_id': asset_id,
        'signal_type': analysis.primary_signal,
        'triggered_at': date.today().isoformat(),
        'direction': analysis.direction,
        'state': 'new',
        'strength': analysis.conviction,
        'attention_score_at_trigger': analysis.attention_score,
        'features_at_trigger': features,
        'ai_analysis_json': analysis.analysis_json,
        'ai_model': analysis.model,
        'ai_prompt_version': analysis.prompt_version,
        'ai_tokens_in': analysis.tokens_in,
        'ai_tokens_out': analysis.tokens_out,
        'ai_latency_ms': analysis.latency_ms,
        'ai_conviction': analysis.conviction,
        'ai_thesis': analysis.thesis,
        'ai_primary_signal': analysis.primary_signal,
    }
