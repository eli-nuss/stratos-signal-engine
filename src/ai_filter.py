"""
AI Filtering Layer for Stratos Signal Engine

Uses Gemini 3 Pro (or fallback models) to analyze top candidates
and provide intelligent ranking and analysis.
"""

import os
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from openai import OpenAI
from dotenv import load_dotenv

from prompts.ta_agent_system_prompt import get_system_prompt

# Load environment variables
load_dotenv()


@dataclass
class AssetAnalysis:
    """Result of AI analysis for a single asset."""
    symbol: str
    attention_score: float
    primary_signal: str
    direction: str  # 'bullish', 'bearish', 'neutral'
    conviction: float  # 0-1
    thesis: str
    key_features: Dict[str, Any]
    analysis: Optional[str] = None


class AIFilter:
    """
    AI-powered filtering layer for the signal engine.
    
    Uses Gemini 3 Pro via OpenAI-compatible API to analyze
    top candidates and provide intelligent insights.
    """
    
    # Model configurations
    MODELS = {
        'gemini-3-pro': {
            'model_id': 'gemini-3-pro-preview',
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'api_key_env': 'GEMINI_API_KEY',
            'max_tokens': 4096,
            'supports_structured': True,
        },
        'gemini-3-flash': {
            'model_id': 'gemini-3-flash-preview',
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'api_key_env': 'GEMINI_API_KEY',
            'max_tokens': 4096,
            'supports_structured': True,
        },
        'gemini-2.5-flash': {
            'model_id': 'gemini-2.5-flash',
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'api_key_env': 'GEMINI_API_KEY',
            'max_tokens': 4096,
            'supports_structured': True,
        },
        'gpt-4.1-mini': {
            'model_id': 'gpt-4.1-mini',
            'base_url': None,  # Use default OpenAI
            'api_key_env': 'OPENAI_API_KEY',
            'max_tokens': 4096,
            'supports_structured': True,
        },
    }
    
    def __init__(
        self,
        model: str = 'gemini-3-pro',
        compact_prompt: bool = False,
        verbose: bool = False
    ):
        """
        Initialize the AI filter.
        
        Args:
            model: Model to use ('gemini-3-pro', 'gemini-2.5-flash', 'gpt-4.1-mini')
            compact_prompt: Use compact system prompt for token efficiency
            verbose: Print debug information
        """
        self.model_name = model
        self.model_config = self.MODELS.get(model, self.MODELS['gpt-4.1-mini'])
        self.compact_prompt = compact_prompt
        self.verbose = verbose
        
        # Initialize client
        self.client = self._create_client()
        self.system_prompt = get_system_prompt(compact=compact_prompt)
    
    def _create_client(self) -> OpenAI:
        """Create OpenAI client with appropriate configuration."""
        api_key = os.getenv(self.model_config['api_key_env'])
        
        if not api_key:
            raise ValueError(
                f"API key not found. Set {self.model_config['api_key_env']} environment variable."
            )
        
        kwargs = {'api_key': api_key}
        
        if self.model_config['base_url']:
            kwargs['base_url'] = self.model_config['base_url']
        
        return OpenAI(**kwargs)
    
    def analyze_candidates(
        self,
        candidates: List[Dict],
        universe_context: Optional[str] = None,
        max_results: int = 10
    ) -> List[AssetAnalysis]:
        """
        Analyze a list of candidate assets and return ranked analysis.
        
        Args:
            candidates: List of dicts with symbol and feature data
            universe_context: Optional context about the universe (e.g., "S&P 500 equities")
            max_results: Maximum number of results to return
            
        Returns:
            List of AssetAnalysis objects, ranked by conviction
        """
        if not candidates:
            return []
        
        # Build the analysis prompt
        prompt = self._build_screening_prompt(candidates, universe_context)
        
        if self.verbose:
            print(f"Analyzing {len(candidates)} candidates with {self.model_name}...")
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_config['model_id'],
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.model_config['max_tokens'],
                temperature=0.3,  # Lower temperature for more consistent analysis
            )
            
            content = response.choices[0].message.content
            
            if self.verbose:
                print(f"Response received: {len(content)} chars")
            
            # Parse the response
            analyses = self._parse_screening_response(content, candidates)
            
            # Sort by conviction and return top results
            analyses.sort(key=lambda x: x.conviction, reverse=True)
            return analyses[:max_results]
            
        except Exception as e:
            if self.verbose:
                print(f"Error during analysis: {e}")
            raise
    
    def analyze_single_asset(
        self,
        symbol: str,
        features: Dict,
        price_history: Optional[List[Dict]] = None,
        detailed: bool = True
    ) -> AssetAnalysis:
        """
        Perform detailed analysis on a single asset.
        
        Args:
            symbol: Asset symbol
            features: Dictionary of calculated features
            price_history: Optional recent price history for context
            detailed: If True, include full analysis text
            
        Returns:
            AssetAnalysis object with detailed insights
        """
        prompt = self._build_single_analysis_prompt(symbol, features, price_history, detailed)
        
        if self.verbose:
            print(f"Analyzing {symbol} with {self.model_name}...")
        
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
            
            content = response.choices[0].message.content
            
            # Parse single asset response
            return self._parse_single_response(symbol, features, content)
            
        except Exception as e:
            if self.verbose:
                print(f"Error during analysis: {e}")
            raise
    
    def _build_screening_prompt(
        self,
        candidates: List[Dict],
        universe_context: Optional[str]
    ) -> str:
        """Build prompt for screening multiple candidates."""
        
        context = f"Universe: {universe_context}\n\n" if universe_context else ""
        
        # Format candidates
        candidates_text = []
        for c in candidates:
            symbol = c.get('symbol', 'UNKNOWN')
            
            # Extract key features for display
            features_summary = {
                'attention_score': c.get('attention_score'),
                'trend_regime': c.get('trend_regime'),
                'roc_20': c.get('roc_20'),
                'droc_20': c.get('droc_20'),
                'vel_ema_5': c.get('vel_ema_5'),
                'accel_ema_5': c.get('accel_ema_5'),
                'bb_width_pctile': c.get('bb_width_pctile'),
                'squeeze_flag': c.get('squeeze_flag'),
                'squeeze_release': c.get('squeeze_release'),
                'rvol_20': c.get('rvol_20'),
                'obv_slope_20': c.get('obv_slope_20'),
                'dist_52w_high': c.get('dist_52w_high'),
                'rs_roc_20': c.get('rs_roc_20'),
                # Active signals
                'signal_squeeze_release': c.get('signal_squeeze_release'),
                'signal_breakout_participation': c.get('signal_breakout_participation'),
                'signal_momentum_inflection': c.get('signal_momentum_inflection'),
                'signal_trend_ignition': c.get('signal_trend_ignition'),
                'signal_rs_breakout': c.get('signal_rs_breakout'),
                'signal_exhaustion': c.get('signal_exhaustion'),
                'signal_trend_breakdown': c.get('signal_trend_breakdown'),
            }
            
            # Remove None values for cleaner display
            features_summary = {k: v for k, v in features_summary.items() if v is not None}
            
            candidates_text.append(f"### {symbol}\n```json\n{json.dumps(features_summary, indent=2)}\n```")
        
        prompt = f"""{context}Analyze these {len(candidates)} candidates and rank them by conviction for medium-term setups.

{chr(10).join(candidates_text)}

For each asset worth attention, provide:
1. Symbol
2. Attention Score (-100 to +100)
3. Primary Signal (the most important active signal)
4. Direction (bullish/bearish/neutral)
5. Conviction (0.0 to 1.0)
6. One-line thesis

Format your response as a JSON array:
```json
[
  {{
    "symbol": "XYZ",
    "attention_score": 45,
    "primary_signal": "momentum_inflection",
    "direction": "bullish",
    "conviction": 0.85,
    "thesis": "Downtrend slowing with acceleration turning positive - early bottom signal"
  }}
]
```

Only include assets that warrant attention. If an asset has no compelling signal, omit it.
Rank by conviction (highest first)."""

        return prompt
    
    def _build_single_analysis_prompt(
        self,
        symbol: str,
        features: Dict,
        price_history: Optional[List[Dict]],
        detailed: bool
    ) -> str:
        """Build prompt for single asset analysis."""
        
        features_json = json.dumps(features, indent=2, default=str)
        
        history_text = ""
        if price_history:
            # Show last 5 days
            recent = price_history[-5:] if len(price_history) > 5 else price_history
            history_text = f"\n\nRecent price history:\n```json\n{json.dumps(recent, indent=2)}\n```"
        
        detail_instruction = """
Provide a comprehensive analysis following this structure:

1. **Regime Assessment**: Current trend regime, volatility state, volume behavior
2. **Key Signals**: Active attention signals, strength, supporting/conflicting evidence
3. **Momentum Dynamics**: Velocity, acceleration, inflection potential
4. **Actionable Insight**: Is this a "pay attention" moment? Entry/exit implications, key levels

""" if detailed else "Provide a concise analysis with attention score, primary signal, direction, conviction, and one-line thesis."
        
        prompt = f"""Analyze {symbol} with the following technical features:

```json
{features_json}
```
{history_text}

{detail_instruction}

Also provide structured output:
```json
{{
  "attention_score": <-100 to 100>,
  "primary_signal": "<signal_type>",
  "direction": "<bullish/bearish/neutral>",
  "conviction": <0.0 to 1.0>,
  "thesis": "<one-line thesis>"
}}
```"""

        return prompt
    
    def _parse_screening_response(
        self,
        content: str,
        candidates: List[Dict]
    ) -> List[AssetAnalysis]:
        """Parse the AI response for screening."""
        
        analyses = []
        
        # Try to extract JSON from response
        try:
            # Find JSON array in response
            start = content.find('[')
            end = content.rfind(']') + 1
            
            if start >= 0 and end > start:
                json_str = content[start:end]
                results = json.loads(json_str)
                
                # Create lookup for original features
                features_lookup = {c.get('symbol'): c for c in candidates}
                
                for r in results:
                    symbol = r.get('symbol')
                    analyses.append(AssetAnalysis(
                        symbol=symbol,
                        attention_score=r.get('attention_score', 0),
                        primary_signal=r.get('primary_signal', 'unknown'),
                        direction=r.get('direction', 'neutral'),
                        conviction=r.get('conviction', 0.5),
                        thesis=r.get('thesis', ''),
                        key_features=features_lookup.get(symbol, {}),
                    ))
        except json.JSONDecodeError:
            if self.verbose:
                print("Failed to parse JSON response, returning empty results")
        
        return analyses
    
    def _parse_single_response(
        self,
        symbol: str,
        features: Dict,
        content: str
    ) -> AssetAnalysis:
        """Parse the AI response for single asset analysis."""
        
        # Default values
        attention_score = features.get('attention_score', 0)
        primary_signal = 'unknown'
        direction = 'neutral'
        conviction = 0.5
        thesis = ''
        
        # Try to extract JSON from response
        try:
            start = content.find('{')
            end = content.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = content[start:end]
                result = json.loads(json_str)
                
                attention_score = result.get('attention_score', attention_score)
                primary_signal = result.get('primary_signal', primary_signal)
                direction = result.get('direction', direction)
                conviction = result.get('conviction', conviction)
                thesis = result.get('thesis', thesis)
        except json.JSONDecodeError:
            if self.verbose:
                print("Failed to parse JSON, using defaults")
        
        # Extract analysis text (everything before the JSON)
        analysis_text = content
        json_start = content.find('```json')
        if json_start > 0:
            analysis_text = content[:json_start].strip()
        
        return AssetAnalysis(
            symbol=symbol,
            attention_score=attention_score,
            primary_signal=primary_signal,
            direction=direction,
            conviction=conviction,
            thesis=thesis,
            key_features=features,
            analysis=analysis_text,
        )


def create_ai_filter(
    model: str = 'gemini-3-pro',
    fallback_model: str = 'gpt-4.1-mini',
    compact_prompt: bool = False,
    verbose: bool = False
) -> AIFilter:
    """
    Factory function to create an AI filter with fallback.
    
    Args:
        model: Primary model to use
        fallback_model: Fallback model if primary fails
        compact_prompt: Use compact system prompt
        verbose: Print debug information
        
    Returns:
        AIFilter instance
    """
    try:
        return AIFilter(model=model, compact_prompt=compact_prompt, verbose=verbose)
    except ValueError as e:
        if verbose:
            print(f"Primary model {model} unavailable: {e}")
            print(f"Falling back to {fallback_model}")
        return AIFilter(model=fallback_model, compact_prompt=compact_prompt, verbose=verbose)


# Example usage
if __name__ == "__main__":
    # Test with sample data
    sample_candidates = [
        {
            'symbol': 'AAPL',
            'attention_score': 45,
            'trend_regime': 'uptrend',
            'roc_20': 0.05,
            'droc_20': 0.02,
            'bb_width_pctile': 15,
            'squeeze_release': True,
            'rvol_20': 1.8,
            'signal_squeeze_release': True,
            'signal_trend_ignition': True,
        },
        {
            'symbol': 'NVDA',
            'attention_score': 60,
            'trend_regime': 'strong_uptrend',
            'roc_20': 0.12,
            'droc_20': -0.01,
            'bb_width_pctile': 45,
            'rvol_20': 1.2,
            'signal_exhaustion': True,
        },
    ]
    
    try:
        ai_filter = create_ai_filter(verbose=True)
        results = ai_filter.analyze_candidates(sample_candidates, universe_context="Tech stocks")
        
        for r in results:
            print(f"\n{r.symbol}: {r.direction} ({r.conviction:.0%} conviction)")
            print(f"  Signal: {r.primary_signal}")
            print(f"  Thesis: {r.thesis}")
    except Exception as e:
        print(f"Test failed: {e}")
