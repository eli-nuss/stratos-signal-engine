"""
AI Filter v3 - Stratos Signal Engine

Updated to use:
- New v2 system prompt with deterministic rule templates
- Strict JSON output format
- Pattern labels, attention levels, entry/exit/invalidation triggers
"""

import os
import json
import time
import yaml
from datetime import date
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from openai import OpenAI

from prompts.ta_agent_system_prompt_v2 import get_system_prompt_v2, SIGNAL_TEMPLATE_SUMMARY


@dataclass
class SignalAnalysisV3:
    """Structured output from AI analysis v3."""
    asset_id: Optional[int] = None
    symbol: str = ""
    pattern_labels: List[str] = field(default_factory=list)
    direction: str = "neutral"
    attention_level: str = "IGNORE"
    priority_rank: int = 0
    confidence: float = 0.0
    state_recommendation: str = "new"
    why_now: List[Dict[str, Any]] = field(default_factory=list)
    entry_triggers: List[str] = field(default_factory=list)
    exit_triggers: List[str] = field(default_factory=list)
    invalidation_triggers: List[str] = field(default_factory=list)
    regime_context: str = "uncertain"
    cross_sectional_context: Dict[str, Any] = field(default_factory=dict)
    next_1_3_day_watchlist: List[str] = field(default_factory=list)
    data_quality_warning: Optional[str] = None
    
    # Metadata
    model: str = ""
    prompt_version: str = "stratos_v2_20251226"
    template_version: str = "signal_templates_v2_20251226"
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    raw_response: str = ""


class AIFilterV3:
    """AI-powered signal filter using Gemini 3 with v2 system prompt."""
    
    MODELS = {
        'gemini-3-pro': {
            'model_id': 'gemini-3-pro-preview',
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'api_key_env': 'GEMINI_API_KEY',
            'max_tokens': 8192,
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
        compact_prompt: bool = False,
        verbose: bool = False
    ):
        self.model_name = model
        self.model_config = self.MODELS.get(model, self.MODELS['gemini-3-flash'])
        self.compact_prompt = compact_prompt
        self.verbose = verbose
        
        # Initialize OpenAI client
        api_key = os.getenv(self.model_config['api_key_env'])
        if not api_key:
            raise ValueError(f"API key not found: {self.model_config['api_key_env']}")
        
        kwargs = {'api_key': api_key}
        if self.model_config['base_url']:
            kwargs['base_url'] = self.model_config['base_url']
        
        self.client = OpenAI(**kwargs)
        
        # Load system prompt
        self.system_prompt = get_system_prompt_v2(compact=compact_prompt)
        
        # Load template library
        self.templates = self._load_templates()
    
    def _load_templates(self) -> Dict[str, Any]:
        """Load signal templates from YAML file."""
        template_path = os.path.join(
            os.path.dirname(__file__),
            'templates',
            'signal_templates_v2_20251226.yaml'
        )
        
        try:
            with open(template_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            if self.verbose:
                print(f"Warning: Could not load templates: {e}")
            return {}
    
    def _format_candidates_payload(
        self,
        candidates: List[Dict[str, Any]],
        universe: str = "US Equities",
        benchmark: str = "SPY"
    ) -> str:
        """Format candidates into JSON payload for the AI."""
        
        # Select key features for each candidate
        formatted_candidates = []
        for c in candidates:
            formatted = {
                'symbol': c.get('symbol'),
                'attention_score': c.get('attention_score'),
                'attention_score_components': c.get('attention_score_components', {}),
                
                # Momentum & Inflection
                'roc_5': round(c.get('roc_5', 0) or 0, 4),
                'roc_20': round(c.get('roc_20', 0) or 0, 4),
                'droc_20': round(c.get('droc_20', 0) or 0, 4),
                'roc_z_20': round(c.get('roc_z_20', 0) or 0, 2),
                'vel_ema_5': round(c.get('vel_ema_5', 0) or 0, 4),
                'accel_ema_5': round(c.get('accel_ema_5', 0) or 0, 4),
                'accel_z_20': round(c.get('accel_z_20', 0) or 0, 2),
                'accel_turn_up': c.get('accel_turn_up', False),
                
                # Trend
                'trend_regime': c.get('trend_regime'),
                'ma_dist_20': round(c.get('ma_dist_20', 0) or 0, 4),
                'ma_dist_50': round(c.get('ma_dist_50', 0) or 0, 4),
                'ma_slope_50': round(c.get('ma_slope_50', 0) or 0, 6),
                
                # Volatility
                'bb_width_pctile': round(c.get('bb_width_pctile', 50) or 50, 1),
                'squeeze_flag': c.get('squeeze_flag', False),
                'squeeze_release': c.get('squeeze_release', False),
                
                # Volume
                'rvol_20': round(c.get('rvol_20', 1) or 1, 2),
                'obv_slope_20': round(c.get('obv_slope_20', 0) or 0, 6),
                
                # Levels
                'dist_52w_high': round(c.get('dist_52w_high', 0) or 0, 4),
                'dist_52w_low': round(c.get('dist_52w_low', 0) or 0, 4),
                'breakout_up_20': c.get('breakout_up_20', False),
                'breakout_down_20': c.get('breakout_down_20', False),
                
                # Relative Strength
                'rs_roc_20': round(c.get('rs_roc_20', 0) or 0, 4),
                'rs_acceleration': round(c.get('rs_acceleration', 0) or 0, 4),
                
                # Cross-sectional
                'cs_rank_roc_20': round(c.get('cs_rank_roc_20', 50) or 50, 1),
                'cs_rank_droc_20': round(c.get('cs_rank_droc_20', 50) or 50, 1),
                'cs_rank_attention_score': round(c.get('cs_rank_attention_score', 50) or 50, 1),
                'cs_unusualness': round(c.get('cs_unusualness', 50) or 50, 1),
                
                # Returns
                'return_1d': round(c.get('return_1d', 0) or 0, 4),
                'return_5d': round(c.get('return_5d', 0) or 0, 4),
                'return_21d': round(c.get('return_21d', 0) or 0, 4),
            }
            formatted_candidates.append(formatted)
        
        payload = {
            'as_of_date': date.today().isoformat(),
            'universe': universe,
            'benchmark': benchmark,
            'candidates': formatted_candidates
        }
        
        return json.dumps(payload, indent=2)
    
    def analyze_candidates(
        self,
        candidates: List[Dict[str, Any]],
        universe_context: str = "US Equities",
        benchmark: str = "SPY",
        max_results: int = 10,
        max_retries: int = 2,
        batch_size: int = 5
    ) -> Tuple[List[SignalAnalysisV3], Dict[str, Any]]:
        """
        Analyze candidates using AI with v2 system prompt.
        
        Args:
            candidates: List of candidate feature dictionaries
            universe_context: Description of the universe
            benchmark: Benchmark symbol
            max_results: Maximum results to return per batch
            max_retries: Number of retries on failure
            batch_size: Number of candidates per AI call (smaller = more reliable)
        
        Returns:
            Tuple of (list of SignalAnalysisV3, metadata dict)
        """
        
        if not candidates:
            return [], {'error': 'No candidates provided'}
        
        all_results = []
        total_tokens_in = 0
        total_tokens_out = 0
        total_latency = 0
        
        # Process in batches for reliability
        for i in range(0, len(candidates), batch_size):
            batch = candidates[i:i + batch_size]
            batch_results, batch_meta = self._analyze_batch(
                batch, universe_context, benchmark, 
                min(max_results, len(batch)), max_retries
            )
            all_results.extend(batch_results)
            total_tokens_in += batch_meta.get('tokens_in', 0)
            total_tokens_out += batch_meta.get('tokens_out', 0)
            total_latency += batch_meta.get('latency_ms', 0)
        
        metadata = {
            'model': self.model_config['model_id'],
            'tokens_in': total_tokens_in,
            'tokens_out': total_tokens_out,
            'latency_ms': total_latency,
            'prompt_version': 'stratos_v2_20251226',
            'template_version': 'signal_templates_v2_20251226',
            'candidates_analyzed': len(candidates),
            'results_returned': len(all_results),
        }
        
        return all_results, metadata
    
    def _analyze_batch(
        self,
        candidates: List[Dict[str, Any]],
        universe_context: str,
        benchmark: str,
        max_results: int,
        max_retries: int
    ) -> Tuple[List[SignalAnalysisV3], Dict[str, Any]]:
        """Analyze a single batch with retry logic."""
        
        # Format payload
        payload = self._format_candidates_payload(candidates, universe_context, benchmark)
        
        # Add template summary to user message
        user_message = f"""Analyze these candidates and return strict JSON output.

IMPORTANT: Return ONLY valid JSON. No markdown, no code blocks, no extra text.

SIGNAL TEMPLATE LIBRARY REFERENCE:
{SIGNAL_TEMPLATE_SUMMARY}

CANDIDATE DATA:
{payload}

Return the top {max_results} most actionable signals. Use ONLY approved pattern labels and trigger conditions.

Respond with ONLY the JSON object, starting with {{ and ending with }}."""
        
        for attempt in range(max_retries + 1):
            start_time = time.time()
            
            try:
                response = self.client.chat.completions.create(
                    model=self.model_config['model_id'],
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    temperature=0.2 if attempt > 0 else 0.3,  # Lower temp on retry
                    max_tokens=self.model_config['max_tokens'],
                )
                
                latency_ms = int((time.time() - start_time) * 1000)
                
                raw_response = response.choices[0].message.content
                tokens_in = response.usage.prompt_tokens if response.usage else 0
                tokens_out = response.usage.completion_tokens if response.usage else 0
                
                if self.verbose:
                    print(f"AI Response ({latency_ms}ms, {tokens_in}/{tokens_out} tokens)")
                
                # Parse JSON response
                results = self._parse_response(raw_response, latency_ms, tokens_in, tokens_out)
                
                # If we got results, return them
                if results:
                    return results, {
                        'tokens_in': tokens_in,
                        'tokens_out': tokens_out,
                        'latency_ms': latency_ms,
                        'attempt': attempt + 1,
                    }
                
                # If no results and we have retries left, try again
                if attempt < max_retries:
                    if self.verbose:
                        print(f"   Retrying ({attempt + 1}/{max_retries})...")
                    time.sleep(1)  # Brief pause before retry
                    continue
                    
            except Exception as e:
                if self.verbose:
                    print(f"AI error (attempt {attempt + 1}): {e}")
                if attempt < max_retries:
                    time.sleep(1)
                    continue
                return [], {'error': str(e)}
        
        return [], {'error': 'Failed after retries'}
    
    def _parse_response(
        self,
        raw_response: str,
        latency_ms: int,
        tokens_in: int,
        tokens_out: int
    ) -> List[SignalAnalysisV3]:
        """Parse the JSON response from AI with robust error handling."""
        
        results = []
        
        try:
            # Clean response (remove markdown code blocks if present)
            cleaned = raw_response.strip()
            if cleaned.startswith('```json'):
                cleaned = cleaned[7:]
            if cleaned.startswith('```'):
                cleaned = cleaned[3:]
            if cleaned.endswith('```'):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            # Try to fix common JSON issues
            cleaned = self._fix_json(cleaned)
            
            # Parse JSON
            data = json.loads(cleaned)
            
            # Extract ranked results
            ranked = data.get('ranked', [])
            
            for i, item in enumerate(ranked):
                analysis = SignalAnalysisV3(
                    asset_id=item.get('asset_id'),
                    symbol=item.get('symbol', ''),
                    pattern_labels=item.get('pattern_labels', []),
                    direction=item.get('direction', 'neutral'),
                    attention_level=item.get('attention_level', 'IGNORE'),
                    priority_rank=item.get('priority_rank', i + 1),
                    confidence=item.get('confidence', 0.0),
                    state_recommendation=item.get('state_recommendation', 'new'),
                    why_now=item.get('why_now', []),
                    entry_triggers=item.get('entry_triggers', []),
                    exit_triggers=item.get('exit_triggers', []),
                    invalidation_triggers=item.get('invalidation_triggers', []),
                    regime_context=item.get('regime_context', 'uncertain'),
                    cross_sectional_context=item.get('cross_sectional_context', {}),
                    next_1_3_day_watchlist=item.get('next_1_3_day_watchlist', []),
                    data_quality_warning=item.get('data_quality_warning'),
                    model=self.model_config['model_id'],
                    prompt_version='stratos_v2_20251226',
                    template_version='signal_templates_v2_20251226',
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    latency_ms=latency_ms,
                    raw_response=raw_response,
                )
                results.append(analysis)
                
        except json.JSONDecodeError as e:
            if self.verbose:
                print(f"JSON parse error: {e}")
                print(f"Raw response: {raw_response[:500]}...")
            # Try partial extraction
            results = self._extract_partial_results(raw_response, latency_ms, tokens_in, tokens_out)
        except Exception as e:
            if self.verbose:
                print(f"Parse error: {e}")
        
        return results
    
    def _fix_json(self, text: str) -> str:
        """Attempt to fix common JSON formatting issues."""
        import re
        
        # Remove trailing commas before ] or }
        text = re.sub(r',\s*([\]\}])', r'\1', text)
        
        # Fix unescaped quotes in strings (common issue)
        # This is a simple heuristic - replace " inside strings with '
        
        # Remove any control characters
        text = ''.join(c for c in text if ord(c) >= 32 or c in '\n\r\t')
        
        return text
    
    def _extract_partial_results(
        self,
        raw_response: str,
        latency_ms: int,
        tokens_in: int,
        tokens_out: int
    ) -> List[SignalAnalysisV3]:
        """Extract partial results from malformed JSON using regex."""
        import re
        
        results = []
        
        # Try to find individual asset blocks with more fields
        # Pattern to match each asset object
        asset_pattern = r'\{[^{}]*"symbol"\s*:\s*"([A-Z]+)"[^{}]*\}'
        
        # Find all potential asset blocks
        for match in re.finditer(r'"symbol"\s*:\s*"([A-Z]+)"', raw_response):
            symbol = match.group(1)
            start_pos = raw_response.rfind('{', 0, match.start())
            
            # Try to extract fields around this symbol
            context = raw_response[max(0, start_pos):min(len(raw_response), match.end() + 2000)]
            
            # Extract fields
            patterns_match = re.search(r'"pattern_labels"\s*:\s*\[([^\]]+)\]', context)
            direction_match = re.search(r'"direction"\s*:\s*"(\w+)"', context)
            attention_match = re.search(r'"attention_level"\s*:\s*"(\w+)"', context)
            confidence_match = re.search(r'"confidence"\s*:\s*([\d.]+)', context)
            regime_match = re.search(r'"regime_context"\s*:\s*"(\w+)"', context)
            
            # Extract why_now
            why_now = []
            why_now_match = re.search(r'"why_now"\s*:\s*\[(.*?)\]', context, re.DOTALL)
            if why_now_match:
                why_items = re.findall(r'\{"feature"\s*:\s*"([^"]+)"\s*,\s*"value"\s*:\s*([^,}]+)\s*,\s*"context"\s*:\s*"([^"]+)"\}', why_now_match.group(1))
                for feat, val, ctx in why_items:
                    try:
                        val = float(val) if '.' in val else val.strip('"')
                    except:
                        val = val.strip('"')
                    why_now.append({'feature': feat, 'value': val, 'context': ctx})
            
            # Extract entry triggers
            entry_triggers = []
            entry_match = re.search(r'"entry_triggers"\s*:\s*\[(.*?)\]', context, re.DOTALL)
            if entry_match:
                entry_triggers = re.findall(r'"([^"]+)"', entry_match.group(1))
            
            # Extract invalidation triggers
            invalidation_triggers = []
            inv_match = re.search(r'"invalidation_triggers"\s*:\s*\[(.*?)\]', context, re.DOTALL)
            if inv_match:
                invalidation_triggers = re.findall(r'"([^"]+)"', inv_match.group(1))
            
            # Extract watchlist
            watchlist = []
            watch_match = re.search(r'"next_1_3_day_watchlist"\s*:\s*\[(.*?)\]', context, re.DOTALL)
            if watch_match:
                watchlist = re.findall(r'"([^"]+)"', watch_match.group(1))
            
            if patterns_match and attention_match:
                patterns = re.findall(r'"([^"]+)"', patterns_match.group(1))
                direction = direction_match.group(1) if direction_match else 'neutral'
                attention = attention_match.group(1)
                confidence = float(confidence_match.group(1)) if confidence_match else 0.5
                regime = regime_match.group(1) if regime_match else 'uncertain'
                
                # Check if we already have this symbol
                if any(r.symbol == symbol for r in results):
                    continue
                
                analysis = SignalAnalysisV3(
                    symbol=symbol,
                    pattern_labels=patterns,
                    direction=direction,
                    attention_level=attention,
                    priority_rank=len(results) + 1,
                    confidence=confidence,
                    regime_context=regime,
                    why_now=why_now,
                    entry_triggers=entry_triggers,
                    invalidation_triggers=invalidation_triggers,
                    next_1_3_day_watchlist=watchlist,
                    model=self.model_config['model_id'],
                    prompt_version='stratos_v2_20251226',
                    template_version='signal_templates_v2_20251226',
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    latency_ms=latency_ms,
                    raw_response=raw_response,
                )
                results.append(analysis)
                
                if self.verbose:
                    print(f"   Extracted partial: {symbol} | {attention} | {confidence:.0%}")
        
        return results
    
    def format_signal_for_storage(self, analysis: SignalAnalysisV3) -> Dict[str, Any]:
        """Format analysis for storage in daily_signals_v2 table."""
        
        return {
            'signal_type': analysis.pattern_labels[0] if analysis.pattern_labels else 'unknown',
            'direction': analysis.direction,
            'state': analysis.state_recommendation,
            'strength': analysis.confidence,
            'ai_analysis_json': {
                'pattern_labels': analysis.pattern_labels,
                'attention_level': analysis.attention_level,
                'priority_rank': analysis.priority_rank,
                'confidence': analysis.confidence,
                'why_now': analysis.why_now,
                'entry_triggers': analysis.entry_triggers,
                'exit_triggers': analysis.exit_triggers,
                'invalidation_triggers': analysis.invalidation_triggers,
                'regime_context': analysis.regime_context,
                'cross_sectional_context': analysis.cross_sectional_context,
                'next_1_3_day_watchlist': analysis.next_1_3_day_watchlist,
                'data_quality_warning': analysis.data_quality_warning,
            },
            'ai_model': analysis.model,
            'ai_prompt_version': analysis.prompt_version,
            'ai_tokens_in': analysis.tokens_in,
            'ai_tokens_out': analysis.tokens_out,
            'ai_latency_ms': analysis.latency_ms,
            'ai_conviction': analysis.confidence,
            'ai_thesis': self._format_thesis(analysis),
            'ai_primary_signal': analysis.pattern_labels[0] if analysis.pattern_labels else None,
        }
    
    def _format_thesis(self, analysis: SignalAnalysisV3) -> str:
        """Format why_now into a thesis string."""
        if not analysis.why_now:
            return ""
        
        parts = []
        for item in analysis.why_now[:3]:
            feature = item.get('feature', '')
            context = item.get('context', '')
            if context:
                parts.append(context)
        
        return "; ".join(parts)


# Test function
if __name__ == '__main__':
    # Test with sample data
    test_candidates = [
        {
            'symbol': 'NFLX',
            'attention_score': -25,
            'attention_score_components': {'trend_breakdown': -25},
            'roc_20': -0.103,
            'droc_20': 0.022,
            'accel_z_20': 0.45,
            'accel_turn_up': True,
            'trend_regime': 'downtrend',
            'bb_width_pctile': 15,
            'squeeze_flag': True,
            'rvol_20': 1.3,
            'dist_52w_low': 0.12,
            'breakout_down_20': False,
            'cs_unusualness': 75,
        },
        {
            'symbol': 'LMT',
            'attention_score': 25,
            'attention_score_components': {'trend_ignition': 25},
            'roc_20': 0.074,
            'droc_20': 0.015,
            'accel_z_20': 0.32,
            'trend_regime': 'uptrend',
            'ma_dist_50': 0.03,
            'ma_slope_50': 0.002,
            'bb_width_pctile': 18,
            'squeeze_release': True,
            'rvol_20': 1.1,
            'cs_unusualness': 65,
        }
    ]
    
    filter = AIFilterV3(model='gemini-3-flash', verbose=True)
    results, metadata = filter.analyze_candidates(test_candidates, max_results=5)
    
    print(f"\nResults: {len(results)}")
    for r in results:
        print(f"\n{r.symbol} | {r.direction} | {r.attention_level} | {r.confidence:.0%}")
        print(f"  Patterns: {r.pattern_labels}")
        print(f"  Entry triggers: {r.entry_triggers[:2]}")
        print(f"  Invalidation: {r.invalidation_triggers[:2]}")
