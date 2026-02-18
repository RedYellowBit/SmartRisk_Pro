from typing import List, Dict, Tuple
from math import sqrt, exp, log
import numpy as np
from domain.entities import RiskScore
from domain.value_objects import UnexpectedLoss, PortfolioCorrelation, ExpectedLoss

class PortfolioRiskAnalytics:
    """
    Advanced portfolio risk analytics for investment banking.
    Implements:
    - Portfolio Expected Loss
    - Portfolio Unexpected Loss with correlation
    - Economic Capital calculation
    - Concentration risk metrics
    - VaR and CVaR calculations
    """
    
    @staticmethod
    def calculate_portfolio_el(risk_scores: List[RiskScore], stressed: bool = False) -> float:
        """Calculate portfolio-level Expected Loss"""
        total_el = sum(rs.calculate_expected_loss(stressed) for rs in risk_scores)
        return total_el
    
    @staticmethod
    def calculate_portfolio_ul_naive(risk_scores: List[RiskScore], stressed: bool = False) -> float:
        """
        Calculate portfolio Unexpected Loss (naive - no correlation).
        UL_portfolio = sqrt(sum(UL_i^2))
        """
        ul_squared_sum = 0.0
        
        for rs in risk_scores:
            ul_calc = UnexpectedLoss(rs.pd, rs.lgd, rs.ead)
            ul_i = ul_calc.calculate(stressed)
            ul_squared_sum += ul_i ** 2
        
        return sqrt(ul_squared_sum)
    
    @staticmethod
    def calculate_portfolio_ul_correlated(
        risk_scores: List[RiskScore],
        asset_correlation: float = 0.15,
        stressed: bool = False
    ) -> float:
        """
        Calculate portfolio Unexpected Loss with correlation.
        Uses single-factor Gaussian copula model.
        
        UL_portfolio = sqrt(sum_i(UL_i^2) + sum_i sum_j(ρ_ij * UL_i * UL_j))
        For single factor: ρ_ij = ρ (constant correlation)
        """
        ul_values = []
        
        for rs in risk_scores:
            ul_calc = UnexpectedLoss(rs.pd, rs.lgd, rs.ead)
            ul_i = ul_calc.calculate(stressed)
            ul_values.append(ul_i)
        
        ul_array = np.array(ul_values)
        n = len(ul_array)
        
        variance_sum = np.sum(ul_array ** 2)
        
        covariance_sum = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                covariance_sum += 2 * asset_correlation * ul_array[i] * ul_array[j]
        
        portfolio_variance = variance_sum + covariance_sum
        portfolio_ul = sqrt(max(portfolio_variance, 0))
        
        return portfolio_ul
    
    @staticmethod
    def calculate_economic_capital(
        risk_scores: List[RiskScore],
        confidence_level: float = 0.999,
        asset_correlation: float = 0.15,
        stressed: bool = False
    ) -> Dict:
        """
        Calculate Economic Capital (EC).
        EC = VaR(α) - EL
        where VaR(α) is Value at Risk at confidence level α
        
        For credit risk: EC ≈ z_α * UL_portfolio
        """
        el = PortfolioRiskAnalytics.calculate_portfolio_el(risk_scores, stressed)
        ul = PortfolioRiskAnalytics.calculate_portfolio_ul_correlated(
            risk_scores, asset_correlation, stressed
        )
        
        from scipy.stats import norm
        z_score = norm.ppf(confidence_level)
        
        var = el + z_score * ul
        
        ec = var - el
        
        return {
            'expected_loss': el,
            'unexpected_loss': ul,
            'value_at_risk': var,
            'economic_capital': ec,
            'confidence_level': confidence_level,
            'asset_correlation': asset_correlation
        }
    
    @staticmethod
    def calculate_concentration_metrics(risk_scores: List[RiskScore]) -> Dict:
        """
        Calculate portfolio concentration metrics.
        - Herfindahl-Hirschman Index (HHI)
        - Top 10 concentration
        - Effective number of exposures
        """
        exposures = [rs.ead.get_total_exposure() for rs in risk_scores]
        total_exposure = sum(exposures)
        
        if total_exposure == 0:
            return {
                'hhi': 0,
                'top_10_concentration': 0,
                'effective_n': 0
            }
        
        shares = [exp / total_exposure for exp in exposures]
        
        hhi = sum(s ** 2 for s in shares)
        
        sorted_exposures = sorted(exposures, reverse=True)
        top_10_exposure = sum(sorted_exposures[:min(10, len(sorted_exposures))])
        top_10_concentration = top_10_exposure / total_exposure
        
        effective_n = 1 / hhi if hhi > 0 else 0
        
        return {
            'hhi': hhi,
            'top_10_concentration': top_10_concentration,
            'effective_n': effective_n,
            'total_exposures': len(risk_scores)
        }
    
    @staticmethod
    def calculate_rating_distribution(risk_scores: List[RiskScore]) -> Dict:
        """Calculate distribution of exposures by rating grade"""
        from domain.value_objects import RatingGrade
        
        rating_scale = RatingGrade.get_rating_scale()
        distribution = {grade.grade: 0.0 for grade in rating_scale}
        
        total_exposure = sum(rs.ead.get_total_exposure() for rs in risk_scores)
        
        for rs in risk_scores:
            exposure = rs.ead.get_total_exposure()
            rating = rs.pd.get_rating_grade()
            if rating in distribution:
                distribution[rating] += exposure
        
        if total_exposure > 0:
            distribution = {k: v / total_exposure for k, v in distribution.items()}
        
        return distribution
    
    @staticmethod
    def calculate_marginal_risk_contribution(
        risk_scores: List[RiskScore],
        asset_correlation: float = 0.15
    ) -> List[Dict]:
        """
        Calculate marginal risk contribution for each exposure.
        MRC_i = ∂(UL_portfolio) / ∂(UL_i)
        """
        ul_portfolio = PortfolioRiskAnalytics.calculate_portfolio_ul_correlated(
            risk_scores, asset_correlation
        )
        
        if ul_portfolio == 0:
            return []
        
        ul_values = []
        for rs in risk_scores:
            ul_calc = UnexpectedLoss(rs.pd, rs.lgd, rs.ead)
            ul_i = ul_calc.calculate()
            ul_values.append(ul_i)
        
        ul_array = np.array(ul_values)
        
        marginal_contributions = []
        for i, rs in enumerate(risk_scores):
            ul_i = ul_values[i]
            
            correlation_weighted_sum = ul_i
            for j, ul_j in enumerate(ul_values):
                if i != j:
                    correlation_weighted_sum += asset_correlation * ul_j
            
            mrc = correlation_weighted_sum / ul_portfolio
            
            marginal_contributions.append({
                'loan_id': rs.loan_id,
                'ul': ul_i,
                'mrc': mrc,
                'contribution_pct': (mrc * ul_i / ul_portfolio) * 100 if ul_portfolio > 0 else 0
            })
        
        return marginal_contributions
