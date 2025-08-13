#!/usr/bin/env python3
"""
Statistical Confidence Service for NOESIS
Implements proper statistical methods for calculating confidence scores
"""

import numpy as np
import math
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from collections import defaultdict
import statistics

@dataclass
class StatisticalConfidence:
    confidence_score: float
    confidence_interval: Tuple[float, float]
    margin_of_error: float
    sample_size: int
    degrees_of_freedom: int
    t_statistic: float
    p_value: float
    effect_size: float
    statistical_power: float
    reliability_score: float

class StatisticalConfidenceService:
    def __init__(self):
        # Critical t-values for different confidence levels (95% confidence)
        self.t_critical_95 = 1.96  # For large sample sizes (n > 30)
        self.t_critical_90 = 1.645
        self.t_critical_99 = 2.576
        
        # Minimum sample sizes for different statistical tests
        self.min_sample_size = 5
        self.recommended_sample_size = 30
        
        # Confidence thresholds
        self.high_confidence_threshold = 0.8
        self.medium_confidence_threshold = 0.6
        self.low_confidence_threshold = 0.4

    def calculate_confidence_interval(self, data: List[float], confidence_level: float = 0.95) -> Tuple[float, float]:
        """
        Calculate confidence interval for a dataset
        Uses t-distribution for small samples, normal distribution for large samples
        """
        if not data or len(data) < 2:
            return (0.0, 0.0)
        
        n = len(data)
        mean = np.mean(data)
        std_error = np.std(data, ddof=1) / math.sqrt(n)
        
        # Choose appropriate critical value
        if n > 30:
            # Use normal distribution for large samples
            if confidence_level == 0.95:
                critical_value = self.t_critical_95
            elif confidence_level == 0.90:
                critical_value = self.t_critical_90
            elif confidence_level == 0.99:
                critical_value = self.t_critical_99
            else:
                critical_value = self.t_critical_95
        else:
            # Use t-distribution for small samples
            degrees_of_freedom = n - 1
            critical_value = self._get_t_critical(degrees_of_freedom, confidence_level)
        
        margin_of_error = critical_value * std_error
        lower_bound = mean - margin_of_error
        upper_bound = mean + margin_of_error
        
        return (lower_bound, upper_bound)

    def _get_t_critical(self, df: int, confidence_level: float) -> float:
        """
        Get t-critical value for given degrees of freedom and confidence level
        Simplified approximation - in production, use scipy.stats.t.ppf
        """
        if df <= 0:
            return self.t_critical_95
        
        # Approximate t-critical values for common confidence levels
        if confidence_level == 0.95:
            if df >= 30:
                return 2.042
            elif df >= 20:
                return 2.086
            elif df >= 10:
                return 2.228
            else:
                return 2.571
        elif confidence_level == 0.90:
            if df >= 30:
                return 1.697
            elif df >= 20:
                return 1.725
            elif df >= 10:
                return 1.812
            else:
                return 2.015
        else:
            return self.t_critical_95

    def calculate_margin_of_error(self, data: List[float], confidence_level: float = 0.95) -> float:
        """Calculate margin of error for a dataset"""
        if not data or len(data) < 2:
            return 0.0
        
        n = len(data)
        std_error = np.std(data, ddof=1) / math.sqrt(n)
        
        if n > 30:
            critical_value = self.t_critical_95
        else:
            degrees_of_freedom = n - 1
            critical_value = self._get_t_critical(degrees_of_freedom, confidence_level)
        
        return critical_value * std_error

    def calculate_effect_size(self, data1: List[float], data2: List[float] = None) -> float:
        """
        Calculate Cohen's d effect size
        If only one dataset provided, calculate effect size relative to zero
        """
        if not data1:
            return 0.0
        
        if data2 is None:
            # Effect size relative to zero
            mean = np.mean(data1)
            std = np.std(data1, ddof=1)
            if std == 0:
                return 0.0
            return abs(mean) / std
        
        # Effect size between two groups
        mean1, mean2 = np.mean(data1), np.mean(data2)
        pooled_std = math.sqrt(((len(data1) - 1) * np.var(data1, ddof=1) + 
                               (len(data2) - 1) * np.var(data2, ddof=1)) / 
                              (len(data1) + len(data2) - 2))
        
        if pooled_std == 0:
            return 0.0
        
        return abs(mean1 - mean2) / pooled_std

    def calculate_statistical_power(self, effect_size: float, sample_size: int, alpha: float = 0.05) -> float:
        """
        Calculate statistical power using simplified approximation
        In production, use scipy.stats.power.ttest_power
        """
        if sample_size < 2 or effect_size <= 0:
            return 0.0
        
        # Simplified power calculation
        # For small effect sizes (d < 0.2), power is typically low
        # For medium effect sizes (0.2 < d < 0.5), power increases with sample size
        # For large effect sizes (d > 0.8), power is typically high
        
        if effect_size < 0.2:
            base_power = 0.3
        elif effect_size < 0.5:
            base_power = 0.6
        else:
            base_power = 0.8
        
        # Adjust for sample size
        if sample_size >= 100:
            sample_multiplier = 1.0
        elif sample_size >= 50:
            sample_multiplier = 0.9
        elif sample_size >= 30:
            sample_multiplier = 0.8
        elif sample_size >= 20:
            sample_multiplier = 0.7
        elif sample_size >= 10:
            sample_multiplier = 0.6
        else:
            sample_multiplier = 0.5
        
        power = min(0.95, base_power * sample_multiplier)
        return power

    def calculate_reliability_score(self, data: List[float], historical_data: List[float] = None) -> float:
        """
        Calculate reliability score based on data consistency and historical patterns
        """
        if not data:
            return 0.0
        
        # Calculate coefficient of variation (CV) - lower is better
        mean = np.mean(data)
        if mean == 0:
            cv = 1.0
        else:
            cv = np.std(data, ddof=1) / abs(mean)
        
        # CV score: 0-0.1 = excellent, 0.1-0.2 = good, 0.2-0.3 = fair, >0.3 = poor
        if cv <= 0.1:
            cv_score = 1.0
        elif cv <= 0.2:
            cv_score = 0.8
        elif cv <= 0.3:
            cv_score = 0.6
        else:
            cv_score = 0.4
        
        # Sample size score
        n = len(data)
        if n >= self.recommended_sample_size:
            size_score = 1.0
        elif n >= self.min_sample_size:
            size_score = 0.5 + (0.5 * (n - self.min_sample_size) / (self.recommended_sample_size - self.min_sample_size))
        else:
            size_score = 0.3
        
        # Historical consistency score
        historical_score = 1.0
        if historical_data and len(historical_data) > 0:
            current_mean = np.mean(data)
            historical_mean = np.mean(historical_data)
            
            if historical_mean != 0:
                consistency_ratio = abs(current_mean - historical_mean) / abs(historical_mean)
                if consistency_ratio <= 0.1:
                    historical_score = 1.0
                elif consistency_ratio <= 0.2:
                    historical_score = 0.8
                elif consistency_ratio <= 0.3:
                    historical_score = 0.6
                else:
                    historical_score = 0.4
        
        # Weighted reliability score
        reliability = (cv_score * 0.4 + size_score * 0.3 + historical_score * 0.3)
        return min(reliability, 1.0)

    def calculate_comprehensive_confidence(self, 
                                        indicators: List[Dict[str, Any]], 
                                        historical_data: Dict[str, List[float]] = None,
                                        location_risk_profile: Dict[str, float] = None) -> StatisticalConfidence:
        """
        Calculate comprehensive statistical confidence score
        """
        if not indicators:
            return StatisticalConfidence(
                confidence_score=0.0,
                confidence_interval=(0.0, 0.0),
                margin_of_error=0.0,
                sample_size=0,
                degrees_of_freedom=0,
                t_statistic=0.0,
                p_value=0.0,
                effect_size=0.0,
                statistical_power=0.0,
                reliability_score=0.0
            )
        
        # Extract values and confidences from indicators
        values = [ind.get('value', 0.0) for ind in indicators]
        confidences = [ind.get('confidence', 0.0) for ind in indicators]
        weights = [ind.get('weight', 1.0) for ind in indicators]
        
        # Calculate weighted average
        if sum(weights) > 0:
            weighted_values = [v * w for v, w in zip(values, weights)]
            weighted_mean = sum(weighted_values) / sum(weights)
        else:
            weighted_mean = np.mean(values) if values else 0.0
        
        # Calculate confidence interval
        confidence_interval = self.calculate_confidence_interval(values)
        margin_of_error = self.calculate_margin_of_error(values)
        
        # Sample size and degrees of freedom
        sample_size = len(values)
        degrees_of_freedom = max(0, sample_size - 1)
        
        # Calculate t-statistic (simplified)
        if sample_size > 1 and np.std(values, ddof=1) > 0:
            t_statistic = abs(weighted_mean) / (np.std(values, ddof=1) / math.sqrt(sample_size))
        else:
            t_statistic = 0.0
        
        # Calculate p-value approximation
        if t_statistic > 0 and degrees_of_freedom > 0:
            # Simplified p-value calculation
            if t_statistic > 3.0:
                p_value = 0.01
            elif t_statistic > 2.0:
                p_value = 0.05
            elif t_statistic > 1.5:
                p_value = 0.1
            else:
                p_value = 0.3
        else:
            p_value = 1.0
        
        # Calculate effect size
        effect_size = self.calculate_effect_size(values)
        
        # Calculate statistical power
        statistical_power = self.calculate_statistical_power(effect_size, sample_size)
        
        # Calculate reliability score
        historical_values = historical_data.get('values', []) if historical_data else []
        reliability_score = self.calculate_reliability_score(values, historical_values)
        
        # Calculate final confidence score using statistical principles
        base_confidence = reliability_score * statistical_power
        
        # Adjust for sample size adequacy
        if sample_size >= self.recommended_sample_size:
            size_adjustment = 1.0
        elif sample_size >= self.min_sample_size:
            size_adjustment = 0.7
        else:
            size_adjustment = 0.4
        
        # Adjust for statistical significance
        significance_adjustment = 1.0
        if p_value < 0.01:
            significance_adjustment = 1.2
        elif p_value < 0.05:
            significance_adjustment = 1.1
        elif p_value > 0.1:
            significance_adjustment = 0.8
        
        # Adjust for effect size
        effect_adjustment = 1.0
        if effect_size > 0.8:
            effect_adjustment = 1.2
        elif effect_size > 0.5:
            effect_adjustment = 1.1
        elif effect_size < 0.2:
            effect_adjustment = 0.8
        
        # Calculate final confidence score
        final_confidence = base_confidence * size_adjustment * significance_adjustment * effect_adjustment
        
        # Apply location risk profile adjustment if available
        if location_risk_profile and 'base_risk' in location_risk_profile:
            location_adjustment = 1.0 + (location_risk_profile['base_risk'] * 0.2)
            final_confidence = min(final_confidence * location_adjustment, 1.0)
        
        return StatisticalConfidence(
            confidence_score=min(final_confidence, 1.0),
            confidence_interval=confidence_interval,
            margin_of_error=margin_of_error,
            sample_size=sample_size,
            degrees_of_freedom=degrees_of_freedom,
            t_statistic=t_statistic,
            p_value=p_value,
            effect_size=effect_size,
            statistical_power=statistical_power,
            reliability_score=reliability_score
        )

    def get_confidence_level_description(self, confidence_score: float) -> str:
        """Get human-readable description of confidence level"""
        if confidence_score >= 0.9:
            return "Very High Confidence"
        elif confidence_score >= 0.8:
            return "High Confidence"
        elif confidence_score >= 0.7:
            return "Moderately High Confidence"
        elif confidence_score >= 0.6:
            return "Moderate Confidence"
        elif confidence_score >= 0.5:
            return "Moderately Low Confidence"
        elif confidence_score >= 0.4:
            return "Low Confidence"
        else:
            return "Very Low Confidence"

    def get_statistical_summary(self, confidence: StatisticalConfidence) -> Dict[str, Any]:
        """Get comprehensive statistical summary"""
        return {
            "confidence_score": round(confidence.confidence_score, 3),
            "confidence_level": self.get_confidence_level_description(confidence.confidence_score),
            "confidence_interval": [round(x, 3) for x in confidence.confidence_interval],
            "margin_of_error": round(confidence.margin_of_error, 3),
            "sample_size": confidence.sample_size,
            "statistical_significance": "Significant" if confidence.p_value < 0.05 else "Not Significant",
            "p_value": round(confidence.p_value, 3),
            "effect_size": round(confidence.effect_size, 3),
            "effect_size_interpretation": self._interpret_effect_size(confidence.effect_size),
            "statistical_power": round(confidence.statistical_power, 3),
            "reliability_score": round(confidence.reliability_score, 3),
            "degrees_of_freedom": confidence.degrees_of_freedom,
            "t_statistic": round(confidence.t_statistic, 3)
        }

    def _interpret_effect_size(self, effect_size: float) -> str:
        """Interpret Cohen's d effect size"""
        if effect_size < 0.2:
            return "Negligible"
        elif effect_size < 0.5:
            return "Small"
        elif effect_size < 0.8:
            return "Medium"
        else:
            return "Large"
