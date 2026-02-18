from typing import List, Optional, Dict
from math import sqrt, exp, log
from scipy.stats import norm
from domain.entities import RiskScore, CapitalPosition
from datetime import datetime

class BaselIIICalculator:
    """
    Basel III capital calculation with full regulatory framework.
    Implements:
    - IRB Foundation and Advanced approaches
    - Standardized approach
    - Capital buffers (conservation, countercyclical, G-SIB)
    - Leverage ratio
    """
    
    MIN_CAR = 0.08
    MIN_TIER1_RATIO = 0.06
    MIN_CET1_RATIO = 0.045
    CAPITAL_CONSERVATION_BUFFER = 0.025
    COUNTERCYCLICAL_BUFFER = 0.0
    GSIB_BUFFER = 0.01
    LEVERAGE_RATIO_MIN = 0.03
    
    @staticmethod
    def calculate_correlation(pd: float, asset_class: str = "corporate") -> float:
        """
        Calculate asset correlation per Basel III IRB formula.
        Different formulas for different asset classes.
        """
        if asset_class == "corporate" or asset_class == "bank":
            r = (0.12 * (1 - exp(-50 * pd)) / (1 - exp(-50)) +
                 0.24 * (1 - (1 - exp(-50 * pd)) / (1 - exp(-50))))
        elif asset_class == "retail_mortgage":
            r = 0.15
        elif asset_class == "retail_revolving":
            r = 0.04
        elif asset_class == "retail_other":
            r = (0.03 * (1 - exp(-35 * pd)) / (1 - exp(-35)) +
                 0.16 * (1 - (1 - exp(-35 * pd)) / (1 - exp(-35))))
        elif asset_class == "sovereign":
            r = (0.12 * (1 - exp(-50 * pd)) / (1 - exp(-50)) +
                 0.24 * (1 - (1 - exp(-50 * pd)) / (1 - exp(-50))))
        else:
            r = 0.15
        
        return min(max(r, 0.0), 1.0)
    
    @staticmethod
    def calculate_maturity_adjustment(pd: float, maturity: float = 2.5) -> float:
        """Calculate maturity adjustment per Basel III"""
        b = (0.11852 - 0.05478 * log(max(pd, 0.0001))) ** 2
        ma = (1 + (maturity - 2.5) * b) / (1 - 1.5 * b)
        return max(ma, 1.0)
    
    @staticmethod
    def calculate_rwa_irb(
        risk_scores: List[RiskScore],
        stressed: bool = False,
        asset_class: str = "corporate"
    ) -> Dict:
        """
        Calculate Risk Weighted Assets using Internal Ratings Based approach.
        Returns detailed breakdown by exposure.
        """
        total_rwa = 0.0
        rwa_details = []
        
        for rs in risk_scores:
            pd = rs.pd.value
            if stressed:
                pd = min(pd * 1.5, 0.9999)
            
            pd = max(pd, 0.0003)
            
            lgd = rs.lgd.get_stressed() if stressed else rs.lgd.value
            ead = rs.ead.get_total_exposure()
            
            if stressed:
                ead = ead * 1.15
            
            correlation = BaselIIICalculator.calculate_correlation(pd, asset_class)
            
            maturity = 2.5
            ma = BaselIIICalculator.calculate_maturity_adjustment(pd, maturity)
            
            if pd < 0.0001:
                k = 0
            else:
                try:
                    pd_quantile = norm.ppf(pd)
                    systematic_quantile = norm.ppf(0.999)
                    
                    numerator = pd_quantile + sqrt(correlation) * systematic_quantile
                    denominator = sqrt(1 - correlation)
                    
                    conditional_pd = norm.cdf(numerator / denominator)
                    
                    k = lgd * conditional_pd - pd * lgd
                    k = k * ma
                    
                    k = max(k, 0)
                    
                    k = min(k, lgd)
                    
                except (ValueError, ZeroDivisionError):
                    k = lgd * 0.5
            
            rwa = k * 12.5 * ead
            
            risk_weight = (rwa / ead) if ead > 0 else 0
            
            total_rwa += rwa
            
            rwa_details.append({
                'loan_id': rs.loan_id,
                'pd': pd,
                'lgd': lgd,
                'ead': ead,
                'correlation': correlation,
                'maturity_adjustment': ma,
                'capital_requirement': k,
                'rwa': rwa,
                'risk_weight': risk_weight
            })
        
        return {
            'total_rwa': total_rwa,
            'details': rwa_details[:20]
        }
    
    @staticmethod
    def calculate_rwa_standardized(risk_scores: List[RiskScore], stressed: bool = False) -> float:
        """Calculate RWA using Standardized Approach (simplified)"""
        total_rwa = 0.0
        
        for rs in risk_scores:
            pd = rs.pd.value
            if stressed:
                pd = min(pd * 1.4, 1.0)
            
            ead = rs.ead.get_total_exposure()
            if stressed:
                ead = ead * 1.1
            
            if pd < 0.01:
                risk_weight = 0.20
            elif pd < 0.03:
                risk_weight = 0.35
            elif pd < 0.10:
                risk_weight = 0.50
            elif pd < 0.20:
                risk_weight = 0.75
            elif pd < 0.50:
                risk_weight = 1.00
            else:
                risk_weight = 1.50
            
            rwa = ead * risk_weight
            total_rwa += rwa
        
        return total_rwa
    
    @staticmethod
    def calculate_capital_position(
        risk_scores: List[RiskScore],
        tier1_capital: float,
        tier2_capital: float,
        scenario: str = "normal",
        use_irb: bool = True,
        asset_class: str = "corporate"
    ) -> tuple[CapitalPosition, Dict]:
        """Calculate capital position with given capital amounts and detailed breakdown"""
        stressed = scenario != "normal"
        
        if use_irb:
            rwa_result = BaselIIICalculator.calculate_rwa_irb(risk_scores, stressed, asset_class)
            total_rwa = rwa_result['total_rwa']
            rwa_details = rwa_result
        else:
            rwa_result = BaselIIICalculator.calculate_rwa_standardized(risk_scores, stressed)
            total_rwa = rwa_result['total_rwa']
            rwa_details = rwa_result
        
        position = CapitalPosition(
            tier1_capital=tier1_capital,
            tier2_capital=tier2_capital,
            total_rwa=total_rwa,
            scenario=scenario,
            calculation_date=datetime.now()
        )
        
        return position, rwa_details
    
    @staticmethod
    def calculate_required_capital(total_rwa: float, include_buffers: bool = True) -> dict:
        """Calculate required capital amounts"""
        min_total = total_rwa * BaselIIICalculator.MIN_CAR
        min_tier1 = total_rwa * BaselIIICalculator.MIN_TIER1_RATIO
        min_cet1 = total_rwa * BaselIIICalculator.MIN_CET1_RATIO
        
        if include_buffers:
            buffer = total_rwa * BaselIIICalculator.CAPITAL_CONSERVATION_BUFFER
            min_total += buffer
            min_tier1 += buffer
            min_cet1 += buffer
        
        return {
            'min_total_capital': min_total,
            'min_tier1_capital': min_tier1,
            'min_cet1_capital': min_cet1,
            'capital_conservation_buffer': total_rwa * BaselIIICalculator.CAPITAL_CONSERVATION_BUFFER if include_buffers else 0
        }

    @staticmethod
    def calculate_rwa_standardized(
        risk_scores: List[RiskScore],
        stressed: bool = False
    ) -> Dict:
        """Calculate RWA using Standardized Approach with detailed breakdown"""
        total_rwa = 0.0
        rwa_details = []
        
        for rs in risk_scores:
            pd = rs.pd.value
            if stressed:
                pd = min(pd * 1.5, 0.9999)
            
            ead = rs.ead.get_total_exposure()
            if stressed:
                ead = ead * 1.15
            
            rating = rs.pd.get_rating_grade()
            
            if rating in ["AAA", "AA+", "AA", "AA-"]:
                risk_weight = 0.20
            elif rating in ["A+", "A", "A-"]:
                risk_weight = 0.50
            elif rating in ["BBB+", "BBB", "BBB-"]:
                risk_weight = 1.00
            elif rating in ["BB+", "BB", "BB-"]:
                risk_weight = 1.00
            elif rating in ["B+", "B", "B-"]:
                risk_weight = 1.50
            else:
                risk_weight = 1.50
            
            rwa = ead * risk_weight
            total_rwa += rwa
            
            rwa_details.append({
                'loan_id': rs.loan_id,
                'pd': pd,
                'rating': rating,
                'ead': ead,
                'risk_weight': risk_weight,
                'rwa': rwa
            })
        
        return {
            'total_rwa': total_rwa,
            'details': rwa_details[:20]
        }
    
    @staticmethod
    def calculate_required_capital(
        total_rwa: float,
        include_buffers: bool = True,
        countercyclical_buffer: float = 0.0,
        gsib_buffer: float = 0.0
    ) -> dict:
        """
        Calculate required capital amounts with full buffer stack.
        Buffer stack: Minimum + Conservation + Countercyclical + G-SIB
        """
        min_total = total_rwa * BaselIIICalculator.MIN_CAR
        min_tier1 = total_rwa * BaselIIICalculator.MIN_TIER1_RATIO
        min_cet1 = total_rwa * BaselIIICalculator.MIN_CET1_RATIO
        
        conservation_buffer = 0.0
        ccyb = 0.0
        gsib = 0.0
        
        if include_buffers:
            conservation_buffer = total_rwa * BaselIIICalculator.CAPITAL_CONSERVATION_BUFFER
            ccyb = total_rwa * countercyclical_buffer
            gsib = total_rwa * gsib_buffer
            
            total_buffer = conservation_buffer + ccyb + gsib
            
            min_total += total_buffer
            min_tier1 += total_buffer
            min_cet1 += total_buffer
        
        return {
            'min_total_capital': min_total,
            'min_tier1_capital': min_tier1,
            'min_cet1_capital': min_cet1,
            'capital_conservation_buffer': conservation_buffer,
            'countercyclical_buffer': ccyb,
            'gsib_buffer': gsib,
            'total_buffer': conservation_buffer + ccyb + gsib,
            'total_requirement_ratio': (min_total / total_rwa) if total_rwa > 0 else 0
        }
    
    @staticmethod
    def calculate_leverage_ratio(tier1_capital: float, total_exposure: float) -> Dict:
        """
        Calculate Basel III Leverage Ratio.
        LR = Tier 1 Capital / Total Exposure Measure
        Minimum: 3%
        """
        leverage_ratio = tier1_capital / total_exposure if total_exposure > 0 else 0
        
        is_compliant = leverage_ratio >= BaselIIICalculator.LEVERAGE_RATIO_MIN
        
        shortfall = 0.0
        if not is_compliant:
            required_tier1 = total_exposure * BaselIIICalculator.LEVERAGE_RATIO_MIN
            shortfall = required_tier1 - tier1_capital
        
        return {
            'leverage_ratio': leverage_ratio,
            'tier1_capital': tier1_capital,
            'total_exposure': total_exposure,
            'minimum_required': BaselIIICalculator.LEVERAGE_RATIO_MIN,
            'is_compliant': is_compliant,
            'shortfall': shortfall
        }
